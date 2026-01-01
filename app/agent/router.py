from app.models.inference import predict_anomaly
from app.agent.memory import save_session, get_session

def agent_decision(session_id, values):
    result = predict_anomaly(values)
    
    is_viral = result.get('is_viral', False)
    explanation = (
        "🔥 Virality detected! The track is showing an unusual growth spike compared to historical patterns."
        if is_viral
        else "The track is following normal growth patterns."
    )

    save_session(session_id, result)
    return {
        "decision": result,
        "explanation": explanation
    }