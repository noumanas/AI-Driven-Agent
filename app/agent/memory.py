SESSION_MEMORY = {}

def save_session(session_id: str, data: list[float]):
    SESSION_MEMORY[session_id] = data

def get_session(session_id: str):
    return SESSION_MEMORY.get(session_id)
    