# pip install sentence-transformers rank-bm25 torch numpy

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder, util

corpus = [
    "Turn on bulb 2 in the living room",
    "Switch off bulb 3",
    "Retrieve logs from motion sensor",
    "Check temperature sensor readings from yesterday",
    "Turn off the fan in bedroom",
    "Turn on the light in the living room"
]

bm25 = BM25Okapi([doc.lower().split() for doc in corpus])
semantic_model = SentenceTransformer("all-MiniLM-L6-v2")
cross_encoder = CrossEncoder("cross-encoder/ms-marco-electra-base")

query = "Switch on the bulb"
tokenized_query = query.lower().split()
query_emb = semantic_model.encode(query, convert_to_tensor=True)
corpus_embs = semantic_model.encode(corpus, convert_to_tensor=True)

bm25_scores = np.array(bm25.get_scores(tokenized_query))
semantic_scores = util.cos_sim(query_emb, corpus_embs)[0].cpu().numpy()

def rrf_fusion(scores1, scores2, k=60):
    # Convert to ranks (1 = best)
    ranks1 = np.argsort(np.argsort(-scores1)) + 1
    ranks2 = np.argsort(np.argsort(-scores2)) + 1
    # RRF fusion
    return 1 / (k + ranks1) + 1 / (k + ranks2)

rrf_scores = rrf_fusion(bm25_scores, semantic_scores)

top_k = 3
top_k_idx = np.argsort(rrf_scores)[::-1][:top_k]
candidate_docs = [corpus[i] for i in top_k_idx]

print(f"\nTop-{top_k} candidates after RRF fusion:\n{candidate_docs}\n")

pairs = [(query, doc) for doc in candidate_docs]
rerank_scores = cross_encoder.predict(pairs)

final_results = sorted(zip(candidate_docs, rerank_scores), key=lambda x: x[1], reverse=True)

print("🔍 Final RRF + Reranked Results:\n")
for rank, (doc, score) in enumerate(final_results, 1):
    print(f"{rank}. {doc}  (Relevance: {score:.4f})")
