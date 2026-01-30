from mem0 import Memory
from app.config import get_settings
from typing import Dict, Any, List

class MemoryService:
    def __init__(self):
        settings = get_settings()
        # Initialize Mem0 with Gemini
        config = {
            "llm": {
                "provider": "google_genai",
                "config": {
                    "model": settings.gemini_model,
                    "api_key": settings.google_api_key
                }
            }
        }
        self.memory = Memory.from_config(config) 

    def get_profile(self, user_id: str) -> Dict[str, Any]:
        """Get all memories for a user to build profile."""
        try:
            memories = self.memory.get_all(user_id=user_id)
            # return formatted profile
            return {"memories": memories}
        except Exception as e:
            print(f"Mem0 Error: {e}")
            return {}

    def add_interaction(self, user_id: str, message: str, role: str):
        try:
            self.memory.add(messages=[{"role": role, "content": message}], user_id=user_id)
        except Exception as e:
            print(f"Mem0 Add Error: {e}")

_memory_service = None

def get_memory_service():
    global _memory_service
    if not _memory_service:
        _memory_service = MemoryService()
    return _memory_service
