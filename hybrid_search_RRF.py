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

query = "Switch on the bulb"
tokenized_query = query.lower().split()
query_embedding = model.encode(tokenized_query, convert_to_tensor=True)

bm25_scores = np.array(bm25.get_scores(tokenized_query))
semantic_scores = util.cos_sim(query_embedding, corpus_embeddings)[0].cpu().numpy()

# Convert to rank positions
bm25_ranks = np.argsort(np.argsort(-bm25_scores)) + 1  # rank 1 = highest
semantic_ranks = np.argsort(np.argsort(-semantic_scores)) + 1

# RRF parameters
k = 60
rrf_scores = 1/(k + bm25_ranks) + 1/(k + semantic_ranks)

# Combine results
results = sorted(
    zip(corpus, bm25_scores, semantic_scores, rrf_scores),
    key=lambda x: x[3],
    reverse=True
)


print("-" * 80)
for i, (doc, b, s, h) in enumerate(results, 1):
    print(f"{i:<5} {doc:<48} {b:.2f}     {s:.4f}     {h:.4f}")