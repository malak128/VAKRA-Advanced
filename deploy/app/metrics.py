"""Prometheus metrics (separate module so the service can be reloaded in tests)."""

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("shortlist_requests_total", "Shortlist requests", ["source"])
LATENCY = Histogram("shortlist_latency_seconds", "End-to-end shortlist latency",
                    buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2, 5))
MODEL_ERRORS = Counter("model_errors_total", "Model failures", ["kind"])
BREAKER_OPEN = Gauge("model_breaker_open", "1 if the circuit breaker is open")
MODEL_ON = Gauge("model_enabled", "1 if the model is switched on")


