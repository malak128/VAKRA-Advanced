"""ToolScout shortlisting API: the Member 2 dense retriever as a cloud microservice.

Request path:  cache -> dense model (with timeout + circuit breaker) -> BM25 fallback.
The model is one component; if it is down, slow or switched off, BM25-split answers
instead, so the API keeps working (degraded quality, not an outage).

Environment variables
  MODEL_PATH           sentence-transformers model or local dir (default BAAI/bge-small-en-v1.5)
  MODEL_TEXT_MODE      tool text mode used at training time (default full)
  MODEL_QUERY_PREFIX   auto / none / literal (default none, matches the fine-tuned model)
  MODEL_TIMEOUT_MS     per-request model budget before falling back (default 1500)
  MODEL_ENABLED        start with the model on (1) or off (0) (default 1)
  BREAKER_FAILURES     consecutive model failures that open the breaker (default 5)
  BREAKER_COOLDOWN_S   seconds the breaker stays open (default 30)
  CACHE_SIZE           in-process LRU entries (default 10000)
  API_KEYS             comma-separated client keys; empty = no auth (demo only)
  ADMIN_TOKEN          token for /admin/* endpoints (failure test switch)
  EAGER_LOAD           fit every pair at startup (default 1)
"""

import asyncio
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from deploy.app.toolsets import build_all_pair_tools
from src.shortlisters.bm25_split import Bm25SplitShortlister
from src.shortlisters.embeddings import EmbeddingShortlister


def _env(name, default):
    return os.environ.get(name, default)


CFG = {
    "model_path": _env("MODEL_PATH", "BAAI/bge-small-en-v1.5"),
    "text_mode": _env("MODEL_TEXT_MODE", "full"),
    "query_prefix": _env("MODEL_QUERY_PREFIX", "none"),
    "timeout_s": int(_env("MODEL_TIMEOUT_MS", "1500")) / 1000,
    "breaker_failures": int(_env("BREAKER_FAILURES", "5")),
    "breaker_cooldown_s": float(_env("BREAKER_COOLDOWN_S", "30")),
    "cache_size": int(_env("CACHE_SIZE", "10000")),
    "api_keys": {k.strip() for k in _env("API_KEYS", "").split(",") if k.strip()},
    "admin_token": _env("ADMIN_TOKEN", ""),
    "eager": _env("EAGER_LOAD", "1") == "1",
}

from deploy.app.metrics import BREAKER_OPEN, LATENCY, MODEL_ERRORS, MODEL_ON, REQUESTS


class LRUCache:
    def __init__(self, size):
        self.size, self.data, self.lock = size, OrderedDict(), threading.Lock()

    def get(self, key):
        with self.lock:
            if key in self.data:
                self.data.move_to_end(key)
                return self.data[key]
        return None

    def put(self, key, value):
        with self.lock:
            self.data[key] = value
            self.data.move_to_end(key)
            while len(self.data) > self.size:
                self.data.popitem(last=False)


class CircuitBreaker:
    """Skip the model for a cooldown after N consecutive failures (avoid piling up on a sick model)."""

    def __init__(self, threshold, cooldown):
        self.threshold, self.cooldown = threshold, cooldown
        self.failures, self.open_until, self.lock = 0, 0.0, threading.Lock()

    def allow(self):
        open_ = time.monotonic() < self.open_until
        BREAKER_OPEN.set(1 if open_ else 0)
        return not open_

    def success(self):
        with self.lock:
            self.failures = 0

    def failure(self):
        with self.lock:
            self.failures += 1
            if self.failures >= self.threshold:
                self.open_until = time.monotonic() + self.cooldown
                self.failures = 0


class Engine:
    def __init__(self):
        self.pair_tools = build_all_pair_tools()
        self.dense, self.lexical = {}, {}
        self.fit_lock = threading.Lock()
        self.model_enabled = _env("MODEL_ENABLED", "1") == "1"
        self.cache = LRUCache(CFG["cache_size"])
        self.breaker = CircuitBreaker(CFG["breaker_failures"], CFG["breaker_cooldown_s"])
        self.pool = ThreadPoolExecutor(max_workers=int(_env("MODEL_THREADS", "4")))
        self.ready = False
        MODEL_ON.set(1 if self.model_enabled else 0)

    def _lexical(self, pair):
        if pair not in self.lexical:
            with self.fit_lock:
                if pair not in self.lexical:
                    self.lexical[pair] = Bm25SplitShortlister().fit(self.pair_tools[pair])
        return self.lexical[pair]

    def _dense(self, pair):
        if pair not in self.dense:
            with self.fit_lock:
                if pair not in self.dense:
                    self.dense[pair] = EmbeddingShortlister(
                        model_name=CFG["model_path"], text_mode=CFG["text_mode"],
                        query_prefix=CFG["query_prefix"],
                    ).fit(self.pair_tools[pair])
        return self.dense[pair]

    def warm(self):
        for pair in self.pair_tools:
            self._lexical(pair)
            if self.model_enabled:
                try:
                    self._dense(pair)
                except Exception:  # model unavailable at boot: serve with fallback
                    MODEL_ERRORS.labels("load").inc()
        self.ready = True

    async def shortlist(self, pair, query, top_k):
        key = (pair, query.strip().lower(), top_k)
        cached = self.cache.get(key)
        if cached is not None:
            return cached, "cache"

        if self.model_enabled and self.breaker.allow():
            loop = asyncio.get_running_loop()
            try:
                tools = await asyncio.wait_for(
                    loop.run_in_executor(self.pool, lambda: self._dense(pair).rank(query, top_k)),
                    timeout=CFG["timeout_s"],
                )
                self.breaker.success()
                self.cache.put(key, tools)
                return tools, "model"
            except asyncio.TimeoutError:
                MODEL_ERRORS.labels("timeout").inc()
                self.breaker.failure()
            except Exception:
                MODEL_ERRORS.labels("exception").inc()
                self.breaker.failure()

        # Fallback answers are not cached, so quality recovers as soon as the model is back.
        return self._lexical(pair).rank(query, top_k), "fallback"


ENGINE: Engine | None = None


@asynccontextmanager
async def lifespan(_app):
    global ENGINE
    ENGINE = Engine()
    if CFG["eager"]:
        threading.Thread(target=ENGINE.warm, daemon=True).start()
    else:
        ENGINE.ready = True
    yield
    ENGINE.pool.shutdown(wait=False)


app = FastAPI(title="ToolScout shortlisting API", version="1.0", lifespan=lifespan)


def require_key(x_api_key: str | None = Header(default=None)):
    if CFG["api_keys"] and x_api_key not in CFG["api_keys"]:
        raise HTTPException(401, "invalid or missing X-API-Key")


def require_admin(x_admin_token: str | None = Header(default=None)):
    if not CFG["admin_token"] or x_admin_token != CFG["admin_token"]:
        raise HTTPException(403, "admin token required")


class ShortlistRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    capability: str
    domain: str
    top_k: int = Field(default=20, ge=1, le=50)


class ShortlistResponse(BaseModel):
    tools: list[str]
    source: str  # model | fallback | cache
    latency_ms: float


@app.post("/v1/shortlist", response_model=ShortlistResponse, dependencies=[Depends(require_key)])
async def shortlist(req: ShortlistRequest):
    pair = (req.capability, req.domain)
    if pair not in ENGINE.pair_tools:
        raise HTTPException(404, f"unknown capability/domain pair {pair}")
    start = time.perf_counter()
    tools, source = await ENGINE.shortlist(pair, req.query, req.top_k)
    elapsed = time.perf_counter() - start
    REQUESTS.labels(source).inc()
    LATENCY.observe(elapsed)
    return ShortlistResponse(tools=tools, source=source, latency_ms=round(elapsed * 1000, 2))


@app.get("/healthz")
def healthz():
    """Liveness: the process is up (the load balancer restarts the container if this fails)."""
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    """Readiness: tools loaded. Stays ready with the model off, because the fallback still serves."""
    if not ENGINE or not ENGINE.ready:
        raise HTTPException(503, "warming up")
    return {"status": "ready", "model_enabled": ENGINE.model_enabled,
            "breaker_open": not ENGINE.breaker.allow(), "pairs": len(ENGINE.pair_tools)}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/admin/model/{state}", dependencies=[Depends(require_admin)])
def set_model(state: str):
    """Failure test switch: POST /admin/model/off simulates the model going down."""
    if state not in {"on", "off"}:
        raise HTTPException(400, "state must be on or off")
    ENGINE.model_enabled = state == "on"
    MODEL_ON.set(1 if ENGINE.model_enabled else 0)
    return {"model_enabled": ENGINE.model_enabled}
