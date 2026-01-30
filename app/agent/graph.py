import asyncio
from typing import Dict, Any, Literal
from langgraph.graph import StateGraph, END
from app.agent.state import AgentState

from app.agent.nodes.router import router_node
from app.agent.nodes.profile import profile_agent_node
from app.agent.nodes.stylist import stylist_node
from app.agent.nodes.search import search_node
from app.agent.nodes.response import response_node

async def orchestrator_node(state: AgentState) -> Dict[str, Any]:
    """
    Runs Router and ProfileAgent in parallel.
    """
    # Create tasks
    # Note: The nodes are async functions, so we call them to get coroutines.
    # However, nodes usually expect just state.
    
    # We call the functions directly.
    t1 = asyncio.create_task(router_node(state))
    t2 = asyncio.create_task(profile_agent_node(state))
    
    results = await asyncio.gather(t1, t2)
    router_res, profile_res = results
    
    # Merge updates
    return {**router_res, **profile_res}

def route_decision(state: AgentState) -> Literal["stylist", "end"]:
    intent = state.get("intent")
    if intent == "search":
        return "stylist"
    return "end"

def build_graph():
    workflow = StateGraph(AgentState)
    
    # Add Nodes
    workflow.add_node("orchestrator", orchestrator_node)
    workflow.add_node("stylist", stylist_node)
    workflow.add_node("search", search_node)
    workflow.add_node("response", response_node)
    
    # Add Edges
    workflow.set_entry_point("orchestrator")
    
    workflow.add_conditional_edges(
        "orchestrator",
        route_decision,
        {
            "stylist": "stylist",
            "end": END
        }
    )
    
    workflow.add_edge("stylist", "search")
    workflow.add_edge("search", "response")
    workflow.add_edge("response", END)
    
    return workflow.compile()
