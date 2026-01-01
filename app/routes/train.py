from fastapi import APIRouter
from app.schemas.requests import TrainRequest
from app.models.trainer import train_model

router = APIRouter()

@router.post("/")
def train(req: TrainRequest):
    return {"message": train_model(req.epochs, req.data_file, req.features)}
