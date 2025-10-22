from fastapi import FastAPI
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder, util
import numpy as np
import torch

# ------------------------------------------------------
#  Initialize FastAPI MCP Server
# ------------------------------------------------------
app = FastAPI(
    title="Hybrid Search MCP Server",
    description="Performs BM25 + Semantic Search + RRF Fusion + Reranking",
    version="1.0.0"
)

# ------------------------------------------------------
#  Load Models and Initialize Data
# ------------------------------------------------------
corpus = [
    "Turn on bulb 2 in the living room",
    "Switch off bulb 3",
    "Retrieve logs from motion sensor",
    "Check temperature sensor readings from yesterday",
    "Turn off the fan in bedroom",
    "Turn on the light in the living room"
]

bm25 = BM25Okapi([doc.lower().split() for doc in corpus])

device = "cuda" if torch.cuda.is_available() else "cpu"
semantic_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=device)

corpus_embeddings = semantic_model.encode(corpus, convert_to_tensor=True)


def reciprocal_rank_fusion(scores1, scores2, k=60):
    ranks1 = np.argsort(np.argsort(-scores1)) + 1
    ranks2 = np.argsort(np.argsort(-scores2)) + 1
    rrf_scores = 1 / (k + ranks1) + 1 / (k + ranks2)
    return rrf_scores


def perform_hybrid_search(query: str, top_k: int = 3):
    tokenized_query = query.lower().split()
    bm25_scores = np.array(bm25.get_scores(tokenized_query))

    query_emb = semantic_model.encode(query, convert_to_tensor=True)
    semantic_scores = util.cos_sim(query_emb, corpus_embeddings)[0].cpu().numpy()

    # Fusion via RRF
    rrf_scores = reciprocal_rank_fusion(bm25_scores, semantic_scores)
    top_indices = np.argsort(rrf_scores)[::-1][:top_k]
    candidates = [corpus[i] for i in top_indices]

    # Rerank with cross-encoder
    pairs = [(query, doc) for doc in candidates]
    rerank_scores = cross_encoder.predict(pairs)
    final_results = sorted(zip(candidates, rerank_scores), key=lambda x: x[1], reverse=True)

    return [{"doc": d, "score": float(s)} for d, s in final_results]

FORBIDDEN_KEYWORDS = ["delete", "format", "drop", "shutdown"]

def sanitize_query(query: str) -> str:
    for word in FORBIDDEN_KEYWORDS:
        if word in query.lower():
            raise ValueError(f"Disallowed command: '{word}' detected.")
    return query

ALLOWED_ACTIONS = ["turn on", "turn off", "retrieve", "check"]

def validate_intent(query: str) -> bool:
    q_lower = query.lower()
    return any(action in q_lower for action in ALLOWED_ACTIONS)

class SearchRequest(BaseModel):
    query: str
    top_k: int = 3

@app.get("/status")
async def status():
    return {
        "status": "OK",
        "components": {
            "bm25": "active",
            "semantic_model": semantic_model.__class__.__name__,
            "cross_encoder": cross_encoder.__class__.__name__,
        },
        "corpus_size": len(corpus)
    }


# @app.post("/search")
# async def search(req: SearchRequest):
#     results = perform_hybrid_search(req.query, req.top_k)
#     return {"query": req.query, "results": results}

@app.post("/search")
async def search(req: SearchRequest):
    # ---- Guardrail checks ----
    try:
        sanitize_query(req.query)
        if not validate_intent(req.query):
            return {"error": "Invalid intent. Allowed actions: turn on/off, retrieve, check."}
    except ValueError as e:
        return {"error": str(e)}

    # ---- Normal search ----
    results = perform_hybrid_search(req.query, req.top_k)
    return {"query": req.query, "results": results}


# uvicorn mcp_server:app --host 0.0.0.0 --port 8000


# curl -X POST http://localhost:8000/search -H "Content-Type: application/json" -d "{\"query\": \"Turn on the lamp in the living room\", \"top_k\": 3}"
# curl -X POST http://localhost:8000/search -H "Content-Type: application/json" -d "{\"query\": \"Turn on bulb 2 in the living room\", \"top_k\": 3}"
# curl -X POST http://localhost:8000/search -H "Content-Type: application/json" -d "{\"query\": \"Delete bulb 2 from the living room\", \"top_k\": 3}"
