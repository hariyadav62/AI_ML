from rank_bm25 import BM25Okapi

corpus = [
    "Turn on bulb 2 in the living room",
    "Switch off bulb 3",
    "Retrieve logs from motion sensor",
    "Check temperature sensor readings from yesterday",
    "Turn off the fan in bedroom"
]

tokenized_corpus = [doc.lower().split() for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)

query = "Switch on bulb"
tokenized_query = query.lower().split()

scores = bm25.get_scores(tokenized_query)
ranked_results = sorted(zip(corpus, scores), key=lambda x: x[1], reverse=True)

for doc, score in ranked_results[:3]:
    print(f"{score:.2f} → {doc}")
