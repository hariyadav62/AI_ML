from rank_bm25 import BM25Okapi
import nltk
nltk.download('punkt_tab')

corpus = [
    "Turn on bulb 2 in the living room",
    "Switch off bulb 3",
    "Retrieve logs from motion sensor",
    "Check temperature sensor readings from yesterday",
    "Turn off the fan in bedroom",
    "Turn on the light in the living room"
]

tokenized_corpus = [nltk.word_tokenize(doc) for doc in corpus]

bm25 = BM25Okapi(tokenized_corpus)

query = "Turn on the light in the living room"

tokenized_query = nltk.word_tokenize(query)

scores = bm25.get_scores(tokenized_query)

print(scores)

