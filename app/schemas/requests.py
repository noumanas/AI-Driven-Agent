from pydantic import BaseModel
from typing import List

class TrainRequest(BaseModel):
    epochs: int = 40
    data_file: str = "tracks_cleaned_data.csv"
    features: List[str] = ["tiktok_views_total", "tiktok_reach_total", "spotify_playlist_reach_total"]

class PredictRequest(BaseModel):
    data: List[float]

class AgentRequest(BaseModel):
    session_id: str
    values: List[float]
    