from typing import TypedDict, List, Dict, Any, Optional
from dataclasses import dataclass, field

class Product(TypedDict):
    product_id: str
    description: str
    image_path: str
    score: float
    categories: Dict[str, Any]

class AgentState(TypedDict):
    """State management for the conversation."""
    # User Input
    messages: List[Dict[str, str]]  # Chat history
    user_query: str
    image_path: Optional[str]  # Path if image is uploaded
    
    # Context
    user_id: str
    profile_context: Dict[str, Any]  # From Mem0
    session_id: str
    
    # Internal Flow
    intent: str  # search, clarify, general
    router_response: Optional[str] # If intent is clarify/general
    generated_queries: List[Dict[str, Any]] # From StylistCore
    
    # Results
    search_results: List[Product]
    final_response: str
    ctas: List[str]
