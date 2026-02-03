"""
Hybrid RAG System - Gradio Interface
=====================================
A Gradio-based web interface for the Hybrid RAG system combining
dense vector retrieval, sparse BM25 retrieval, and RRF fusion.

Deploy to Hugging Face Spaces or run locally.
"""

import json
import os
import time
import hashlib
from typing import List, Dict, Tuple
from dataclasses import dataclass

import numpy as np
import gradio as gr

# NLP & Embeddings
from sentence_transformers import SentenceTransformer

# Vector store & BM25
import faiss
from rank_bm25 import BM25Okapi

# LLM
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class Config:
    TOP_K_DENSE: int = 10
    TOP_K_SPARSE: int = 10
    TOP_N_FINAL: int = 5
    RRF_K: int = 60
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    LLM_MODEL: str = "google/flan-t5-base"
    DATA_DIR: str = "data"
    CORPUS_FILE: str = "corpus.json"

config = Config()


# =============================================================================
# Data Classes
# =============================================================================
@dataclass
class Chunk:
    chunk_id: str
    text: str
    title: str
    url: str
    chunk_index: int
    token_count: int


# =============================================================================
# Retriever Classes
# =============================================================================
class DenseRetriever:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks = None
        self.embeddings = None
    
    def build_index(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        texts = [chunk.text for chunk in chunks]
        print(f"Embedding {len(texts)} chunks...")
        self.embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        faiss.normalize_L2(self.embeddings)
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(self.embeddings)
        print(f"FAISS index built with {self.index.ntotal} vectors")
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        scores, indices = self.index.search(query_embedding, top_k)
        return [(self.chunks[idx], float(score)) for idx, score in zip(indices[0], scores[0]) if idx < len(self.chunks)]


class SparseRetriever:
    def __init__(self):
        self.bm25 = None
        self.chunks = None
    
    def tokenize(self, text: str) -> List[str]:
        return [t for t in text.lower().split() if len(t) > 2]
    
    def build_index(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        print(f"Building BM25 index for {len(chunks)} chunks...")
        tokenized_corpus = [self.tokenize(chunk.text) for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        print("BM25 index built")
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        scores = self.bm25.get_scores(self.tokenize(query))
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[idx], float(scores[idx])) for idx in top_indices]


class HybridRetriever:
    def __init__(self, dense: DenseRetriever, sparse: SparseRetriever, rrf_k: int = 60):
        self.dense = dense
        self.sparse = sparse
        self.rrf_k = rrf_k
    
    def search(self, query: str, top_k_dense: int = 10, top_k_sparse: int = 10, 
               top_n_final: int = 5, mode: str = "hybrid") -> Dict:
        start_time = time.time()
        
        dense_results = self.dense.search(query, top_k_dense)
        sparse_results = self.sparse.search(query, top_k_sparse)
        
        if mode == "dense":
            final_results = [(c, s, s, 0.0) for c, s in dense_results[:top_n_final]]
        elif mode == "sparse":
            final_results = [(c, s, 0.0, s) for c, s in sparse_results[:top_n_final]]
        else:  # hybrid with RRF
            rrf_scores, dense_scores, sparse_scores, chunk_map = {}, {}, {}, {}
            for rank, (chunk, score) in enumerate(dense_results, 1):
                rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0) + 1/(self.rrf_k + rank)
                dense_scores[chunk.chunk_id] = score
                chunk_map[chunk.chunk_id] = chunk
            for rank, (chunk, score) in enumerate(sparse_results, 1):
                rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0) + 1/(self.rrf_k + rank)
                sparse_scores[chunk.chunk_id] = score
                chunk_map[chunk.chunk_id] = chunk
            
            sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
            final_results = [
                (chunk_map[cid], score, dense_scores.get(cid, 0), sparse_scores.get(cid, 0)) 
                for cid, score in sorted_results[:top_n_final]
            ]
        
        retrieval_time = time.time() - start_time
        return {
            "results": final_results,
            "dense_results": dense_results,
            "sparse_results": sparse_results,
            "retrieval_time": retrieval_time
        }


# =============================================================================
# Response Generator
# =============================================================================
class ResponseGenerator:
    def __init__(self, model_name: str = "google/flan-t5-base"):
        print(f"Loading LLM: {model_name}")
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        print(f"Model loaded on {self.device}")
    
    def generate(self, query: str, chunks: List[Tuple], max_tokens: int = 256) -> str:
        context = "\n\n".join([f"[{c[0].title}]: {c[0].text}" for c in chunks])
        prompt = f"Answer the question based on the context.\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"
        
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True).to(self.device)
        outputs = self.model.generate(**inputs, max_new_tokens=max_tokens, num_beams=4, early_stopping=True)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


# =============================================================================
# Load System
# =============================================================================
def load_system():
    """Load the RAG system components."""
    global dense_retriever, sparse_retriever, hybrid_retriever, generator, all_chunks
    
    # Load corpus
    corpus_path = os.path.join(config.DATA_DIR, config.CORPUS_FILE)
    
    if not os.path.exists(corpus_path):
        print(f"Corpus not found at {corpus_path}. Please run hybrid_rag_system.ipynb first.")
        return False
    
    with open(corpus_path, 'r', encoding='utf-8') as f:
        corpus_data = json.load(f)
    
    all_chunks = [Chunk(**item) for item in corpus_data]
    print(f"Loaded {len(all_chunks)} chunks")
    
    # Build retrievers
    dense_retriever = DenseRetriever(config.EMBEDDING_MODEL)
    dense_retriever.build_index(all_chunks)
    
    sparse_retriever = SparseRetriever()
    sparse_retriever.build_index(all_chunks)
    
    hybrid_retriever = HybridRetriever(dense_retriever, sparse_retriever, config.RRF_K)
    
    # Load generator
    generator = ResponseGenerator(config.LLM_MODEL)
    
    return True


# =============================================================================
# RAG Query Function
# =============================================================================
def query_rag(question: str, mode: str = "Hybrid", top_k: int = 5) -> Tuple[str, str, str, str]:
    """
    Process a question through the RAG pipeline.
    
    Returns:
        Tuple of (answer, sources_text, scores_text, timing_text)
    """
    if not question.strip():
        return "Please enter a question.", "", "", ""
    
    start_time = time.time()
    
    # Map mode
    mode_map = {"Hybrid": "hybrid", "Dense Only": "dense", "Sparse Only": "sparse"}
    retrieval_mode = mode_map.get(mode, "hybrid")
    
    # Retrieve
    retrieval = hybrid_retriever.search(
        query=question,
        top_k_dense=config.TOP_K_DENSE,
        top_k_sparse=config.TOP_K_SPARSE,
        top_n_final=top_k,
        mode=retrieval_mode
    )
    
    # Generate answer
    answer = generator.generate(question, retrieval['results'])
    
    total_time = time.time() - start_time
    
    # Format sources
    sources_lines = []
    for i, (chunk, rrf, dense, sparse) in enumerate(retrieval['results'], 1):
        sources_lines.append(f"**{i}. {chunk.title}**")
        sources_lines.append(f"   URL: {chunk.url}")
        sources_lines.append(f"   Text: {chunk.text[:200]}...")
        sources_lines.append("")
    sources_text = "\n".join(sources_lines)
    
    # Format scores
    scores_lines = ["| Rank | Title | RRF Score | Dense | Sparse |", "|------|-------|-----------|-------|--------|"]
    for i, (chunk, rrf, dense, sparse) in enumerate(retrieval['results'], 1):
        title_short = chunk.title[:30] + "..." if len(chunk.title) > 30 else chunk.title
        scores_lines.append(f"| {i} | {title_short} | {rrf:.4f} | {dense:.4f} | {sparse:.4f} |")
    scores_text = "\n".join(scores_lines)
    
    # Format timing
    timing_text = f"""
**Performance Metrics:**
- Retrieval Time: {retrieval['retrieval_time']:.3f}s
- Total Time: {total_time:.3f}s
- Mode: {mode}
- Top-K: {top_k}
"""
    
    return answer, sources_text, scores_text, timing_text


# =============================================================================
# Gradio Interface
# =============================================================================
def create_interface():
    """Create the Gradio interface."""
    
    with gr.Blocks(
        title="Hybrid RAG System",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container { max-width: 1200px !important; }
        .answer-box { font-size: 1.1em; line-height: 1.6; }
        """
    ) as demo:
        gr.Markdown("""
        # 🔍 Hybrid RAG System
        
        A Retrieval-Augmented Generation system combining **Dense Vector Retrieval** (FAISS), 
        **Sparse Keyword Retrieval** (BM25), and **Reciprocal Rank Fusion** (RRF).
        
        Built for BITS Pilani Conversational AI Assignment 2.
        """)
        
        with gr.Row():
            with gr.Column(scale=2):
                question_input = gr.Textbox(
                    label="❓ Your Question",
                    placeholder="Ask a question about Wikipedia articles...",
                    lines=2
                )
                
                with gr.Row():
                    mode_dropdown = gr.Dropdown(
                        choices=["Hybrid", "Dense Only", "Sparse Only"],
                        value="Hybrid",
                        label="🔧 Retrieval Mode"
                    )
                    top_k_slider = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=5,
                        step=1,
                        label="📊 Top-K Results"
                    )
                
                submit_btn = gr.Button("🚀 Get Answer", variant="primary")
            
            with gr.Column(scale=3):
                answer_output = gr.Textbox(
                    label="💡 Answer",
                    lines=4,
                    elem_classes=["answer-box"]
                )
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📚 Retrieved Sources")
                sources_output = gr.Markdown()
            
            with gr.Column():
                gr.Markdown("### 📈 Retrieval Scores")
                scores_output = gr.Markdown()
        
        timing_output = gr.Markdown()
        
        # Event handlers
        submit_btn.click(
            fn=query_rag,
            inputs=[question_input, mode_dropdown, top_k_slider],
            outputs=[answer_output, sources_output, scores_output, timing_output]
        )
        
        question_input.submit(
            fn=query_rag,
            inputs=[question_input, mode_dropdown, top_k_slider],
            outputs=[answer_output, sources_output, scores_output, timing_output]
        )
        
        # Example questions
        gr.Markdown("### 💡 Example Questions")
        gr.Examples(
            examples=[
                ["What is artificial intelligence?"],
                ["Who invented the telephone?"],
                ["What is the capital of France?"],
                ["How does photosynthesis work?"],
                ["When was World War II?"]
            ],
            inputs=question_input
        )
        
        gr.Markdown("""
        ---
        **System Info:**
        - Embedding Model: `all-MiniLM-L6-v2`
        - LLM: `google/flan-t5-base`
        - RRF Constant (k): 60
        """)
    
    return demo


# =============================================================================
# Main
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("   Hybrid RAG System - Gradio Interface")
    print("=" * 60)
    
    # Load system
    print("\nLoading system components...")
    if not load_system():
        print("\n⚠️  Failed to load system. Please run hybrid_rag_system.ipynb first to create the corpus.")
        print("   Then run this script again.")
        exit(1)
    
    print("\n✅ System loaded successfully!")
    print("\nStarting Gradio interface...")
    
    # Create and launch interface
    demo = create_interface()
    demo.launch(
        share=True,  # Set to True for public link
        server_name="0.0.0.0",
        server_port=7860
    )
