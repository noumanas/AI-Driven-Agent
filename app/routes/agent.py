from fastapi import APIRouter
from app.schemas.requests import AgentRequest
from app.agent.router import agent_decision

router = APIRouter()

@router.post("/")
async def agent(request: AgentRequest):
    return agent_decision(request.session_id, request.values)