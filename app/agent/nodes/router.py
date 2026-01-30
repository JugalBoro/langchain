from typing import Dict, Any
from google import genai
from google.genai import types
import json
from app.config import get_settings
from app.agent.state import AgentState

class Router:
    def __init__(self):
        settings = get_settings()
        self.client = genai.Client(api_key=settings.google_api_key)
        self.model_name = settings.gemini_model

    async def run(self, state: AgentState) -> Dict[str, Any]:
        """
        Classifies user intent and routes accordingly.
        """
        user_query = state["user_query"]
        history = state.get("messages", [])

        prompt = """
        You are the Router for a fashion stylist agent. Classify the user's intent into one of three categories:
        
        1. "search": Valid fashion-related query (finding products, style advice leading to products).
        2. "clarify": Ambiguous query requiring more info to be useful.
        3. "general": Non-fashion, off-topic, harmful, or simple chitchat.
        
        If intent is "clarify" or "general", provide a response and 3-5 CTAs.
        If intent is "search", response and CTAs can be null.

        Output JSON format:
        {
            "intent": "search" | "clarify" | "general",
            "response": "string or null",
            "ctas": ["string"] or []
        }
        """
        
        try:
             # Build simple history string
            history_str = "\n".join([f"{m['role']}: {m['content']}" for m in history[-5:]])
            full_prompt = f"{prompt}\n\nContext:\n{history_str}\n\nCurrent User Query: {user_query}"
            
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1
                )
            )
            
            result = json.loads(response.text)
            
            return {
                "intent": result.get("intent", "general"),
                "router_response": result.get("response"),
                "ctas": result.get("ctas", [])
            }

        except Exception as e:
            print(f"Router Error: {e}")
            return {"intent": "general", "router_response": "I encountered an error. How can I help you?", "ctas": []}

def router_node(state: AgentState):
    router = Router()
    import asyncio
    # Since run is async, we need to handle it. LangGraph nodes can be async.
    # We will assume the graph runner handles async, so we just return the awaitable or run it.
    # Actually, let's make the node async.
    return asyncio.run(router.run(state)) 

# Better approach for async node in LangGraph:
async def router_node_async(state: AgentState):
    router = Router()
    return await router.run(state)
