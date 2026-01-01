from fastapi import APIRouter
from app.schemas.requests import PredictRequest
from app.models.inference import predict_anomaly

router = APIRouter()

@router.post("/")
async def predict(request: PredictRequest):
    return predict_anomaly(request.data)    