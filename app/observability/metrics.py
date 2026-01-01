from prometheus_client import Counter, Histogram, generate_latest
from fastapi import Request

REQUEST_COUNT = Counter(
    "http_requests_total", "Total HTTP requests", ["method", "endpoint"]
)

REQUEST_LATENCY = Histogram(
    "http_request_latency_seconds", "Request latency", ["endpoint"]
)

def setup_metrics(app):
    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        endpoint = request.url.path
        REQUEST_COUNT.labels(request.method, endpoint).inc()
        with REQUEST_LATENCY.labels(endpoint).time():
            return await call_next(request)

    @app.get("/metrics")
    def metrics():
        return generate_latest()