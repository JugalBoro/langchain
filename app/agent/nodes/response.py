from typing import Dict, Any, List
from google import genai
from google.genai import types
from app.config import get_settings
from app.agent.state import AgentState

class ResponseNode:
    def __init__(self):
        settings = get_settings()
        self.client = genai.Client(api_key=settings.google_api_key)
        self.model_name = settings.gemini_model

    async def run(self, state: AgentState) -> Dict[str, Any]:
        """
        Synthesizes final response and CTAs.
        """
        user_query = state["user_query"]
        results = state.get("search_results", [])
        
        # Prepare results text
        top_results = results[:5]
        result_text = "\n".join([f"- {p['description']} (ID: {p['product_id']})" for p in top_results])
        
        prompt = f"""
        You are a fashion stylist.
        User Query: "{user_query}"
        
        Found Products:
        {result_text}
        
        Task:
        1. Write a helpful, engaging response recommending these products. Mention specific features.
        2. Suggest 3 Call-to-Action (CTA) questions for the user to refine their search or explore more.
        
        Output JSON:
        {{
            "response": "...",
            "ctas": ["...", "...", "..."]
        }}
        """
        
        try:
             response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.7
                )
            )
             
             result_json = response.text
             # Parse JSON roughly if needed, usually Gemini respects mime_type
             import json
             data = json.loads(result_json)
             
             return {
                 "final_response": data.get("response"),
                 "ctas": data.get("ctas", [])
             }
             
        except Exception as e:
            print(f"ResponseNode Error: {e}")
            return {
                "final_response": "I found some great options for you. Please check the results below.",
                "ctas": ["Show me more options", "Filter by price", "Different color"]
            }

async def response_node(state: AgentState):
    node = ResponseNode()
    return await node.run(state)
