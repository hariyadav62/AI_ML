from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util
import numpy as np

corpus = [
    "Turn on bulb 2 in the living room",
    "Switch off bulb 3",
    "Retrieve logs from motion sensor",
    "Check temperature sensor readings from yesterday",
    "Turn off the fan in bedroom",
    "Turn on the light in the living room"
]

tokenized_corpus = [doc.lower().split()for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)

model = SentenceTransformer('all-MiniLM-L6-v2')
corpus_embeddings = model.encode(corpus, convert_to_tensor=True)

query = "Turn on the light in the living room"
tokenized_query = query.lower().split()
query_embedding = model.encode(tokenized_query, convert_to_tensor=True)

bm25_scores = np.array(bm25.get_scores(tokenized_query))
semantic_scores = util.cos_sim(query_embedding, corpus_embeddings)[0].cpu().numpy()

# normalize the scores
def normalize(scores):
    min_s, max_s = np.min(scores), np.max(scores)
    if max_s - min_s == 0:
        return np.zeros_like(scores)
    return (scores - min_s) / (max_s - min_s)

bm25_norm = normalize(bm25_scores)
semantic_norm = normalize(semantic_scores)

w_bm25 = 0.4
w_semantic = 0.6

hybrid_scores = w_bm25 * bm25_norm + w_semantic * semantic_norm

ranked_results = sorted(zip(corpus, bm25_norm, semantic_norm, hybrid_scores), key=lambda x: x[3], reverse=True)

print("-" * 80)
for i, (doc, b, s, h) in enumerate(ranked_results, 1):
    print(f"{i:<5} {doc:<48} {b:.2f}     {s:.4f}     {h:.4f}")