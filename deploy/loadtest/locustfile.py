"""Stepped load test for the ToolScout API.

Each simulated user picks a real dev-split question and calls POST /v1/shortlist,
then waits 1-3 s (a human typing a request into an agent). Users rise in steps
until the system breaks; Locust writes per-second history to CSV for plot_results.py.

  locust -f deploy/loadtest/locustfile.py --host https://YOUR-SERVICE-URL \
         --headless --csv deploy/loadtest/results/step --html deploy/loadtest/results/step.html

Env: API_KEY (if the service requires one), CACHE_BUST=1 (default) adds a random
suffix to most queries so we measure the model, not the cache.
STEPS="10,25,50,100,150,200,300,400,600,800"  STEP_SECONDS=60
"""

import json
import os
import random
from pathlib import Path

from locust import HttpUser, LoadTestShape, between, task

QUERIES = json.loads((Path(__file__).parent / "queries.json").read_text(encoding="utf-8"))
API_KEY = os.environ.get("API_KEY", "")
CACHE_BUST = os.environ.get("CACHE_BUST", "1") == "1"
REPEAT_SHARE = float(os.environ.get("REPEAT_SHARE", "0.2"))  # share of repeated (cacheable) queries


class AgentUser(HttpUser):
    wait_time = between(1, 3)

    @task
    def shortlist(self):
        q = random.choice(QUERIES)
        query = q["query"]
        if CACHE_BUST and random.random() > REPEAT_SHARE:
            query = f"{query} (req {random.randint(0, 10**9)})"
        headers = {"X-API-Key": API_KEY} if API_KEY else {}
        with self.client.post(
            "/v1/shortlist",
            json={"query": query, "capability": q["capability"], "domain": q["domain"], "top_k": 20},
            headers=headers, name="/v1/shortlist", catch_response=True,
        ) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
            else:
                src = r.json().get("source")
                # Record the answer source as a separate pseudo-request for the report.
                self.environment.events.request.fire(
                    request_type="SOURCE", name=src, response_time=0, response_length=0,
                    exception=None, context={},
                )


class StepShape(LoadTestShape):
    steps = [int(x) for x in os.environ.get("STEPS", "10,25,50,100,150,200,300,400,600,800").split(",")]
    step_s = int(os.environ.get("STEP_SECONDS", "60"))

    def tick(self):
        t = self.get_run_time()
        idx = int(t // self.step_s)
        if idx >= len(self.steps):
            return None
        users = self.steps[idx]
        return users, max(5, users // 5)  # spawn rate
