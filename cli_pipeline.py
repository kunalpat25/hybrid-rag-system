#!/usr/bin/env python3
"""
Hybrid RAG System - Command Line Interface Pipeline
====================================================
BITS Pilani - Conversational AI Assignment 2

Single-command execution of the complete RAG evaluation pipeline.

Usage:
    python cli_pipeline.py --data_dir ./data --output_dir ./results
    python cli_pipeline.py --help
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from rank_bm25 import BM25Okapi
from rouge_score import rouge_scorer
from bert_score import score as bert_score
import nltk
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re


# ==============================================================================
# ANSWER VALIDATION (Reject garbage answers)
# ==============================================================================
GARBAGE_ANSWER_PATTERNS = [
    r'^\d+\)\.$',           # Matches "3).", "4).", etc.
    r'^\[\d+\]\.$',         # Matches "[2].", "[3].", etc.
    r'^\d+$',               # Just a number
    r'^[\[\]\(\)\.\d\s]+$', # Only brackets, dots, numbers
    r'^Text \d+:',          # Starts with "Text 1:"
    r'^N/A$',               # N/A
    r'^None$',              # None
]

def is_valid_answer(answer: str) -> bool:
    """Check if an answer is valid (not garbage)."""
    if not answer or len(answer.strip()) < 3:
        return False
    
    answer = answer.strip()
    for pattern in GARBAGE_ANSWER_PATTERNS:
        if re.match(pattern, answer, re.IGNORECASE):
            return False
    
    # Must have at least 2 actual words
    words = [w for w in answer.split() if len(w) > 1 and w.isalpha()]
    return len(words) >= 2


# ==============================================================================
# CONFIGURATION
# ==============================================================================
class Config:
    """Configuration for the Hybrid RAG CLI Pipeline."""
    # Embedding Model
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    
    # LLM for Generation
    LLM_MODEL = "google/flan-t5-large"
    LLM_MAX_INPUT_TOKENS = 512
    LLM_MAX_NEW_TOKENS = 128
    
    # Retrieval Parameters
    TOP_N_BM25 = 10
    TOP_N_DENSE = 10
    TOP_N_FINAL = 3
    
    # Hybrid Fusion
    BM25_WEIGHT = 0.3
    DENSE_WEIGHT = 0.7
    
    # Question Distribution
    NUM_FACTUAL = 40
    NUM_COMPARATIVE = 20
    NUM_INFERENTIAL = 20
    NUM_MULTIHOP = 20
    
    # Device
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==============================================================================
# NLTK SETUP
# ==============================================================================
def setup_nltk():
    """Download required NLTK data."""
    for resource in ['punkt', 'stopwords', 'punkt_tab']:
        try:
            nltk.data.find(f'tokenizers/{resource}' if 'punkt' in resource else f'corpora/{resource}')
        except LookupError:
            nltk.download(resource, quiet=True)


# ==============================================================================
# IMPROVED BM25 TOKENIZER
# ==============================================================================
class ImprovedBM25Tokenizer:
    """Academic-grade BM25 tokenization with stemming and stopword removal."""
    
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
    
    def tokenize(self, text: str) -> list:
        """Tokenize with linguistic preprocessing."""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        tokens = word_tokenize(text)
        tokens = [self.stemmer.stem(t) for t in tokens if t not in self.stop_words and len(t) > 2]
        return tokens


# ==============================================================================
# HYBRID RETRIEVER
# ==============================================================================
class HybridRetriever:
    """Hybrid BM25 + Dense retrieval with RRF fusion."""
    
    def __init__(self, corpus: list, config: Config):
        self.config = config
        self.corpus = corpus
        self.tokenizer = ImprovedBM25Tokenizer()
        
        print("  - Building BM25 index...")
        tokenized_corpus = [self.tokenizer.tokenize(doc) for doc in corpus]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
        print("  - Loading embedding model...")
        self.embedding_model = SentenceTransformer(config.EMBEDDING_MODEL, device=config.DEVICE)
        
        print("  - Encoding corpus embeddings...")
        self.corpus_embeddings = self.embedding_model.encode(
            corpus, convert_to_tensor=True, show_progress_bar=True
        )
    
    def retrieve(self, query: str, top_n: int = None) -> list:
        """Retrieve documents using hybrid fusion."""
        top_n = top_n or self.config.TOP_N_FINAL
        
        # BM25 retrieval
        tokenized_query = self.tokenizer.tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_top_indices = np.argsort(bm25_scores)[-self.config.TOP_N_BM25:][::-1]
        
        # Dense retrieval
        query_embedding = self.embedding_model.encode(query, convert_to_tensor=True)
        similarities = torch.nn.functional.cosine_similarity(
            query_embedding.unsqueeze(0), self.corpus_embeddings
        )
        dense_top_indices = torch.argsort(similarities, descending=True)[:self.config.TOP_N_DENSE].cpu().numpy()
        
        # RRF Fusion
        rrf_scores = {}
        k = 60
        
        for rank, idx in enumerate(bm25_top_indices):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + self.config.BM25_WEIGHT / (k + rank + 1)
        
        for rank, idx in enumerate(dense_top_indices):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + self.config.DENSE_WEIGHT / (k + rank + 1)
        
        # Sort by RRF score and return top_n
        sorted_indices = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_n]
        
        return [(self.corpus[idx], rrf_scores[idx]) for idx in sorted_indices]


# ==============================================================================
# RESPONSE GENERATOR
# ==============================================================================
class ResponseGenerator:
    """LLM-based response generation with smart context fitting."""
    
    def __init__(self, config: Config):
        self.config = config
        print("  - Loading LLM tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL)
        print("  - Loading LLM model...")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(config.LLM_MODEL).to(config.DEVICE)
        self.model.eval()
    
    def _fit_context(self, chunks: list, query: str) -> str:
        """Smart context fitting - prioritizes top-ranked chunks."""
        prompt_template = "Answer the question based on the context.\n\nContext: {context}\n\nQuestion: {question}\n\nAnswer:"
        overhead = len(self.tokenizer.encode(prompt_template.format(context="", question=query)))
        available_tokens = self.config.LLM_MAX_INPUT_TOKENS - overhead - 20
        
        fitted_chunks = []
        current_tokens = 0
        
        for chunk, score in chunks:
            chunk_tokens = len(self.tokenizer.encode(chunk))
            if current_tokens + chunk_tokens <= available_tokens:
                fitted_chunks.append(chunk)
                current_tokens += chunk_tokens
            else:
                remaining = available_tokens - current_tokens
                if remaining > 50:
                    truncated = self.tokenizer.decode(
                        self.tokenizer.encode(chunk)[:remaining],
                        skip_special_tokens=True
                    )
                    fitted_chunks.append(truncated)
                break
        
        return "\n\n".join(fitted_chunks)
    
    def generate(self, query: str, retrieved_chunks: list) -> str:
        """Generate response from retrieved chunks."""
        context = self._fit_context(retrieved_chunks, query)
        
        prompt = f"Answer the question based on the context.\n\nContext: {context}\n\nQuestion: {query}\n\nAnswer:"
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=self.config.LLM_MAX_INPUT_TOKENS,
            truncation=True
        ).to(self.config.DEVICE)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.LLM_MAX_NEW_TOKENS,
                num_beams=4,
                early_stopping=True,
                do_sample=False
            )
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


# ==============================================================================
# EVALUATION METRICS
# ==============================================================================
class EvaluationMetrics:
    """Standard and novel evaluation metrics."""
    
    def __init__(self):
        self.rouge = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    def compute_rouge(self, prediction: str, reference: str) -> dict:
        """Compute ROUGE scores."""
        scores = self.rouge.score(reference, prediction)
        return {
            'rouge1': scores['rouge1'].fmeasure,
            'rouge2': scores['rouge2'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure
        }
    
    def compute_bertscore(self, predictions: list, references: list) -> dict:
        """Compute BERTScore."""
        P, R, F1 = bert_score(predictions, references, lang="en", verbose=False)
        return {
            'precision': P.mean().item(),
            'recall': R.mean().item(),
            'f1': F1.mean().item()
        }
    
    def entity_coverage(self, prediction: str, reference: str) -> float:
        """Novel metric: Entity coverage ratio."""
        ref_entities = set(re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', reference))
        if not ref_entities:
            return 1.0
        pred_entities = set(re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', prediction))
        overlap = len(ref_entities & pred_entities)
        return overlap / len(ref_entities)
    
    def groundedness(self, answer: str, context: str) -> float:
        """Novel metric: Answer groundedness in context."""
        answer_words = set(word_tokenize(answer.lower()))
        context_words = set(word_tokenize(context.lower()))
        stop_words = set(stopwords.words('english'))
        
        answer_content = answer_words - stop_words
        if not answer_content:
            return 1.0
        
        grounded = len(answer_content & context_words)
        return grounded / len(answer_content)


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def load_corpus(data_dir: str) -> list:
    """Load corpus from saved files or dataset."""
    corpus_path = Path(data_dir) / "corpus.json"
    
    if corpus_path.exists():
        print(f"Loading corpus from {corpus_path}")
        with open(corpus_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    print("Loading SQuAD dataset...")
    dataset = load_dataset("squad", split="train[:2000]")
    corpus = list(set(dataset['context']))
    
    # Save for future use
    os.makedirs(data_dir, exist_ok=True)
    with open(corpus_path, 'w', encoding='utf-8') as f:
        json.dump(corpus, f)
    
    return corpus


def load_qa_dataset(data_dir: str) -> list:
    """Load Q&A dataset from saved files or generate."""
    qa_path = Path(data_dir) / "qa_dataset.json"
    
    if qa_path.exists():
        print(f"Loading Q&A dataset from {qa_path}")
        with open(qa_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    print("Loading SQuAD dataset for Q&A pairs...")
    dataset = load_dataset("squad", split="validation[:100]")
    
    qa_dataset = []
    for item in dataset:
        qa_dataset.append({
            'question': item['question'],
            'answer': item['answers']['text'][0] if item['answers']['text'] else "",
            'context': item['context'],
            'type': 'factual'
        })
    
    # Save for future use
    os.makedirs(data_dir, exist_ok=True)
    with open(qa_path, 'w', encoding='utf-8') as f:
        json.dump(qa_dataset, f)
    
    return qa_dataset


def run_evaluation(retriever, generator, qa_dataset, metrics, output_dir):
    """Run full evaluation pipeline."""
    results = []
    predictions = []
    references = []
    
    print(f"\nEvaluating on {len(qa_dataset)} questions...")
    
    for i, qa in enumerate(qa_dataset):
        if (i + 1) % 10 == 0:
            print(f"  Progress: {i + 1}/{len(qa_dataset)}")
        
        query = qa['question']
        reference = qa['answer']
        
        # Retrieve and generate
        retrieved = retriever.retrieve(query)
        prediction = generator.generate(query, retrieved)
        
        # Compute metrics
        rouge_scores = metrics.compute_rouge(prediction, reference)
        context_text = " ".join([chunk for chunk, _ in retrieved])
        
        result = {
            'question': query,
            'reference': reference,
            'prediction': prediction,
            'type': qa.get('type', 'unknown'),
            'rouge1': rouge_scores['rouge1'],
            'rouge2': rouge_scores['rouge2'],
            'rougeL': rouge_scores['rougeL'],
            'entity_coverage': metrics.entity_coverage(prediction, reference),
            'groundedness': metrics.groundedness(prediction, context_text)
        }
        
        results.append(result)
        predictions.append(prediction)
        references.append(reference)
    
    # Compute BERTScore
    print("Computing BERTScore...")
    bertscore = metrics.compute_bertscore(predictions, references)
    
    # Aggregate results
    df = pd.DataFrame(results)
    
    summary = {
        'total_questions': len(qa_dataset),
        'rouge1_mean': df['rouge1'].mean(),
        'rouge2_mean': df['rouge2'].mean(),
        'rougeL_mean': df['rougeL'].mean(),
        'bertscore_f1': bertscore['f1'],
        'entity_coverage_mean': df['entity_coverage'].mean(),
        'groundedness_mean': df['groundedness'].mean()
    }
    
    # By question type
    for qtype in df['type'].unique():
        type_df = df[df['type'] == qtype]
        summary[f'{qtype}_rougeL'] = type_df['rougeL'].mean()
        summary[f'{qtype}_count'] = len(type_df)
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    
    df.to_csv(Path(output_dir) / "detailed_results.csv", index=False)
    
    with open(Path(output_dir) / "summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    return summary, df


def print_summary(summary: dict):
    """Print evaluation summary."""
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Total Questions: {summary['total_questions']}")
    print(f"\nGeneration Quality Metrics:")
    print(f"  ROUGE-1:          {summary['rouge1_mean']:.4f}")
    print(f"  ROUGE-2:          {summary['rouge2_mean']:.4f}")
    print(f"  ROUGE-L:          {summary['rougeL_mean']:.4f}")
    print(f"  BERTScore F1:     {summary['bertscore_f1']:.4f}")
    print(f"\nNovel Metrics:")
    print(f"  Entity Coverage:  {summary['entity_coverage_mean']:.4f}")
    print(f"  Groundedness:     {summary['groundedness_mean']:.4f}")
    print("=" * 60)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Hybrid RAG System - Evaluation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python cli_pipeline.py --data_dir ./data --output_dir ./results
    python cli_pipeline.py --data_dir /content/drive/MyDrive/data --output_dir ./output
        """
    )
    
    parser.add_argument(
        '--data_dir',
        type=str,
        default='./data',
        help='Directory containing corpus and Q&A data (default: ./data)'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./results',
        help='Directory to save evaluation results (default: ./results)'
    )
    
    parser.add_argument(
        '--max_questions',
        type=int,
        default=None,
        help='Maximum number of questions to evaluate (default: all)'
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("HYBRID RAG SYSTEM - CLI EVALUATION PIPELINE")
    print("BITS Pilani - Conversational AI Assignment 2")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Data Directory:   {args.data_dir}")
    print(f"  Output Directory: {args.output_dir}")
    print(f"  Device:           {Config.DEVICE}")
    print(f"  LLM Model:        {Config.LLM_MODEL}")
    
    # Setup
    print("\n[1/5] Setting up NLTK...")
    setup_nltk()
    
    # Load data
    print("\n[2/5] Loading data...")
    corpus = load_corpus(args.data_dir)
    print(f"  Corpus size: {len(corpus)} documents")
    
    qa_dataset = load_qa_dataset(args.data_dir)
    if args.max_questions:
        qa_dataset = qa_dataset[:args.max_questions]
    print(f"  Q&A dataset: {len(qa_dataset)} questions")
    
    # Initialize components
    print("\n[3/5] Initializing retriever...")
    config = Config()
    retriever = HybridRetriever(corpus, config)
    
    print("\n[4/5] Initializing generator...")
    generator = ResponseGenerator(config)
    
    # Run evaluation
    print("\n[5/5] Running evaluation...")
    metrics = EvaluationMetrics()
    summary, results_df = run_evaluation(
        retriever, generator, qa_dataset, metrics, args.output_dir
    )
    
    # Print summary
    print_summary(summary)
    
    print(f"\nResults saved to: {args.output_dir}")
    print("  - detailed_results.csv")
    print("  - summary.json")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
