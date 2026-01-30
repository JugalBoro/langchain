from app.agent.state import AgentState
from app.services.memory import get_memory_service

async def profile_agent_node(state: AgentState):
    """
    Retrieves user profile context from Mem0.
    """
    user_id = state.get("user_id", "default_user")
    memory_service = get_memory_service()
    
    profile = memory_service.get_profile(user_id)
    
    return {"profile_context": profile}
