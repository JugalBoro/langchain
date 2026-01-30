from typing import List, Dict, Any
from google import genai
from google.genai import types
import json
from app.config import get_settings
from app.agent.state import AgentState

class StylistCore:
    def __init__(self):
        settings = get_settings()
        self.client = genai.Client(api_key=settings.google_api_key)
        self.model_name = settings.gemini_model

    async def run(self, state: AgentState) -> Dict[str, Any]:
        """
        Generates search queries based on user request and profile.
        """
        user_query = state["user_query"]
        profile = state.get("profile_context", {})
        
        # Extract profile details
        memories = profile.get("memories", [])
        profile_str = "\n".join([f"- {m}" for m in memories]) if memories else "No specific profile data."

        prompt = """
        You are the Stylist Core. Your goal is to translate the user's fashion request into effective search queries for a vector database.
        
        You have access to the user's profile:
        {profile_str}
        
        User Request: "{user_query}"
        
        Determine the best query expansion strategy:
        - "hyde": For vague requests (e.g., "vacation outfit"), generate a hypothetical product description.
        - "direct": For specific requests (e.g., "red dress"), generate specific queries.
        - "variation": For general items (e.g., "sneakers"), generate semantic variations.
        
        Generate 3-5 queries. Each query should have a 'text' and a 'budget' (how many items to fetch, total 20).
        Also extract strict filters if applicable (e.g., color, category).
        
        Output JSON:
        {
            "strategy": "hyde" | "direct" | "variation",
            "queries": [
                {"text": "query string 1", "budget": 5},
                ...
            ],
            "filters": {"color": "...", "category": "..."} or null
        }
        """
        
        try:
            full_prompt = prompt.replace("{profile_str}", str(profile_str)).replace("{user_query}", user_query)
            
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.3
                )
            )
            
            result = json.loads(response.text)
            return {"generated_queries": result.get("queries", []), "filters": result.get("filters")}
            
        except Exception as e:
            print(f"StylistCore Error: {e}")
            # Fallback
            return {
                "generated_queries": [{"text": user_query, "budget": 10}], 
                "filters": None
            }

async def stylist_node(state: AgentState):
    stylist = StylistCore()
    return await stylist.run(state)
