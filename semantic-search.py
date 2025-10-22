from sentence_transformers import SentenceTransformer, util

corpus = [
    "Turn on bulb 2 in the living room",
    "Switch off bulb 3",
    "Retrieve logs from motion sensor",
    "Check temperature sensor readings from yesterday",
    "Turn off the fan in bedroom",
    "Turn on the light in the living room"
]

model = SentenceTransformer('all-MiniLM-L6-v2')

corpus_embeddings = model.encode(corpus, convert_to_tensor=True)

query = "Turn on the light in the living room"

query_embedding = model.encode(query, convert_to_tensor=True)

similarities = util.cos_sim(query_embedding, corpus_embeddings)[0]

results = sorted(
    zip(corpus, similarities),
    key=lambda x: x[1],
    reverse=True
)

top_k = 3

for i, (doc, score) in enumerate(results[:top_k], start=1):
    print(f"{i}. {doc}  (Similarity: {score:.4f})")