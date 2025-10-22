# pip install sentence-transformers rank-bm25 torch numpy gradio

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder, util
import gradio as gr
import os
import json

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

def rrf_fusion(scores1, scores2, k=60):
    ranks1 = np.argsort(np.argsort(-scores1)) + 1
    ranks2 = np.argsort(np.argsort(-scores2)) + 1
    return 1 / (k + ranks1) + 1 / (k + ranks2)


FEEDBACK_FILE = "feedback.json"

def load_feedback():
    if os.path.exists(FEEDBACK_FILE):
        with open(FEEDBACK_FILE, "r") as f:
            return json.load(f)
    return {}

def save_feedback(data):
    with open(FEEDBACK_FILE, "w") as f:
        json.dump(data, f, indent=2)

feedback_data = load_feedback()

def apply_feedback_adjustment(results):
    adjusted = []
    for doc, score in results:
        fb = feedback_data.get(doc, {"reward": 0, "penalty": 0})
        adjusted_score = score + 0.2 * fb["reward"] - 0.3 * fb["penalty"]
        adjusted.append((doc, adjusted_score))
    return sorted(adjusted, key=lambda x: x[1], reverse=True)

def add_feedback(doc, is_positive):
    fb = feedback_data.get(doc, {"reward": 0, "penalty": 0})
    if is_positive:
        fb["reward"] += 1
    else:
        fb["penalty"] += 1
    feedback_data[doc] = fb
    save_feedback(feedback_data)
    return f"Feedback recorded for: {doc} ({'👍' if is_positive else '👎'})"


def hybrid_search(query):
    tokenized_query = query.lower().split()
    query_emb = semantic_model.encode(query, convert_to_tensor=True)
    corpus_embs = semantic_model.encode(corpus, convert_to_tensor=True)

    bm25_scores = np.array(bm25.get_scores(tokenized_query))
    semantic_scores = util.cos_sim(query_emb, corpus_embs)[0].cpu().numpy()
    rrf_scores = 1 / (60 + np.argsort(np.argsort(-bm25_scores))) + 1 / (60 + np.argsort(np.argsort(-semantic_scores)))
    top_k = 3
    top_k_idx = np.argsort(rrf_scores)[::-1][:top_k]
    candidate_docs = [corpus[i] for i in top_k_idx]

    pairs = [(query, doc) for doc in candidate_docs]
    rerank_scores = cross_encoder.predict(pairs)
    final_results = sorted(zip(candidate_docs, rerank_scores), key=lambda x: x[1], reverse=True)
    adjusted_results = apply_feedback_adjustment(final_results)

    formatted = "\n\n".join([f"**{i+1}.** {doc}  \n*(Relevance: {score:.4f})*" 
                             for i, (doc, score) in enumerate(adjusted_results)])
    return formatted

with gr.Blocks(theme="default") as demo:
    gr.Markdown("## 💡 IoT Hybrid Search (BM25 + Semantic + RRF + Rerank + Feedback)")

    with gr.Row():
        query = gr.Textbox(
            lines=2,
            label="Your IoT Command",
            placeholder="Example: Turn on the lamp in the living room",
        )
        search_btn = gr.Button("🔍 Search", variant="primary")

    result_boxes = []
    feedback_outputs = []

    with gr.Column() as results_section:
        for i in range(3):  # Top 3 results
            with gr.Group():
                doc_display = gr.Markdown(label=f"Result {i+1}")
                with gr.Row():
                    btn_pos = gr.Button("👍", scale=1)
                    btn_neg = gr.Button("👎", scale=1)
                fb_output = gr.Textbox(label="Feedback", visible=False)
                result_boxes.append(doc_display)
                feedback_outputs.append(fb_output)

                # Connect buttons to feedback
                btn_pos.click(lambda text: add_feedback(text, True), inputs=doc_display, outputs=fb_output)
                btn_neg.click(lambda text: add_feedback(text, False), inputs=doc_display, outputs=fb_output)


    def run_search(query):
        tokenized_query = query.lower().split()
        query_emb = semantic_model.encode(query, convert_to_tensor=True)
        corpus_embs = semantic_model.encode(corpus, convert_to_tensor=True)

        bm25_scores = np.array(bm25.get_scores(tokenized_query))
        semantic_scores = util.cos_sim(query_emb, corpus_embs)[0].cpu().numpy()
        rrf_scores = 1 / (60 + np.argsort(np.argsort(-bm25_scores))) + 1 / (60 + np.argsort(np.argsort(-semantic_scores)))
        top_k = 3
        top_k_idx = np.argsort(rrf_scores)[::-1][:top_k]
        candidate_docs = [corpus[i] for i in top_k_idx]

        pairs = [(query, doc) for doc in candidate_docs]
        rerank_scores = cross_encoder.predict(pairs)
        final_results = sorted(zip(candidate_docs, rerank_scores), key=lambda x: x[1], reverse=True)
        adjusted_results = apply_feedback_adjustment(final_results)

        results_md = [f"**{i+1}.** {doc}\n*(Relevance: {score:.4f})*" for i, (doc, score) in enumerate(adjusted_results)]
        # Fill top 3 boxes
        out = []
        for i in range(3):
            out.append(results_md[i] if i < len(results_md) else "")
        return out

    search_btn.click(run_search, inputs=query, outputs=result_boxes)
    query.submit(run_search, inputs=query, outputs=result_boxes)

demo.launch()

