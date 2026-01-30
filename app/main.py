from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import json
import logging
from typing import Optional

from app.config import get_settings
from app.models import ChatResponse, ChatMessage, ProductResult
from app.agent.graph import build_graph
from app.services.embedding_service import get_embedding_service
from app.services.memory import get_memory_service

# Initialize FastAPI app
app = FastAPI(
    title="Fashion Search API",
    description="Agentic multimodal fashion search system",
    version="1.0.0"
)

# Get settings
settings = get_settings()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount images directory
images_dir = Path("data/images")
images_dir.mkdir(parents=True, exist_ok=True)
app.mount("/images", StaticFiles(directory=str(images_dir)), name="images")

# Global graph instance
agent_graph = None

@app.on_event("startup")
async def startup_event():
    global agent_graph
    print("Initializing services...")
    get_embedding_service()
    get_memory_service()
    agent_graph = build_graph()
    print("Services and Agent initialized.")

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.post("/api/chat", response_model=ChatResponse)
async def chat(
    message: Optional[str] = Form(None),
    chat_history: Optional[str] = Form(None)
):
    try:
         # Parse history
        history = []
        if chat_history:
            try:
                history_data = json.loads(chat_history)
                history = history_data
            except:
                pass

        user_id = "default_user" # In real app, extracting from auth

        # Initialize State
        initial_state = {
            "messages": history,
            "user_query": message or "",
            "user_id": user_id,
            "profile_context": {},
            "intent": "",
            "generated_queries": [],
            "search_results": [],
            "final_response": "",
            "ctas": []
        }
        
        # Invoke Graph
        result = await agent_graph.ainvoke(initial_state)
        
        # Handle response based on intent path
        intent = result.get("intent")
        
        if intent in ["clarify", "general"]:
            final_resp = result.get("router_response", "I'm not sure.")
            ctas = result.get("ctas", [])
            products = []
        else:
            final_resp = result.get("final_response", "Here are key items.")
            ctas = result.get("ctas", [])
            
            # Map search results to model
            raw_results = result.get("search_results", [])
            products = []
            for r in raw_results:
                products.append(ProductResult(
                    product_id=r["product_id"],
                    description=r["description"],
                    image_path=r.get("image_path", ""),
                    score=r["score"],
                    categories=r.get("categories")
                ))

        return ChatResponse(
            assistant_message=final_resp,
            results=products,
            ctas=ctas
        )

    except Exception as e:
        logging.error(f"Error in chat endpoint: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
