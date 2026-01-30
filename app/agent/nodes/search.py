from typing import Dict, Any, List
from app.agent.state import AgentState, Product
from app.services.retriever import get_retriever_service

async def search_node(state: AgentState) -> Dict[str, Any]:
    """
    Executes search queries against Qdrant and aggregates results.
    """
    queries = state.get("generated_queries", [])
    filters = state.get("filters") # Need to ensure state has this field or handled via other means. 
    # Current AgentState definition might miss 'filters', but we can pass it via generated_queries logic or update state definition.
    # Let's assume generated_queries might carry it or we just passed it in return of Stylist.
    
    # Note: State update from Stylist returns 'filters'.
    
    retriever = get_retriever_service()
    
    all_results = []
    seen_ids = set()
    
    # Check if we should search by image (if image path provided)
    # The architecture says Stylist generates queries. If image is present, maybe Stylist included an image query?
    # Or we handle hybrid here. For backend refactor, let's focus on text queries from Stylist.
    
    for query_obj in queries:
        text = query_obj.get("text")
        budget = query_obj.get("budget", 5)
        
        if not text:
            continue
            
        # Execute search
        results = await retriever.search_by_text(
            queries=[text],
            top_k=budget,
            filters=filters
        )
        
        for res in results:
            if res.product_id not in seen_ids:
                all_results.append({
                    "product_id": res.product_id,
                    "description": res.description,
                    "image_path": res.image_path,
                    "score": res.score,
                    "categories": res.categories or {}
                })
                seen_ids.add(res.product_id)
    
    # Sort by score
    all_results.sort(key=lambda x: x["score"], reverse=True)
    
    return {"search_results": all_results}
