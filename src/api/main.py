from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.pipeline import SocraticPipeline

app = FastAPI(title="SocraticQA-AI API", version="1.0.0")

print("[API] Pipeline başlatılıyor...")
pipeline = SocraticPipeline(ambiguity_threshold=0.60)

class QueryRequest(BaseModel):
    query: str
    threshold: Optional[float] = 0.60

class QueryResponse(BaseModel):
    action: str
    ambiguity_score: Optional[float] = None
    options: Optional[List[str]] = []
    clarification_turn: Optional[int] = None
    message: str

@app.get("/")
def health_check():
    return {"status": "active", "service": "SocraticQA-AI"}

@app.post("/chat", response_model=QueryResponse)
def chat_endpoint(request: QueryRequest):
    user_query = request.query.strip()
    if not user_query:
        raise HTTPException(status_code=400, detail="Sorgu boş olamaz.")
    
    result = pipeline.process_query(user_query, custom_threshold=request.threshold)
    return QueryResponse(
        action=result["action"],
        ambiguity_score=result["ambiguity_score"],
        options=result.get("options", []),
        clarification_turn=result.get("clarification_turn"),
        message=result["message"]
    )

@app.post("/reset")
def reset_endpoint():
    pipeline.reset_session()
    return {"status": "success", "message": "Oturum sıfırlandı."}
