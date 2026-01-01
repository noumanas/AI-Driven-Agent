from fastapi import FastAPI
from app.routes import train, predict, agent
from app.observability.metrics import setup_metrics

app =FastAPI(title="AI-Driven-Agent")

setup_metrics(app)

app.include_router(train.router,prefix="/train",tags=["train"])
app.include_router(predict.router,prefix="/predict",tags=["predict"])
app.include_router(agent.router,prefix="/agent",tags=["agent"])

@app.get("/health")
def health():
    return {"status": "ok"}