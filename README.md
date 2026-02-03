# Hybrid RAG System with Automated Evaluation

A Retrieval-Augmented Generation system combining **Dense Vector Retrieval** (FAISS), **Sparse Keyword Retrieval** (BM25), and **Reciprocal Rank Fusion** (RRF) for answering questions from Wikipedia articles.

**BITS Pilani - Conversational AI Assignment 2**

---

## 📁 Project Structure

```
├── hybrid_rag_system.ipynb      # Main RAG implementation
├── evaluation_pipeline.ipynb    # Q&A generation & evaluation
├── app.py                       # Gradio web interface
├── README.md                    # This file
├── data/
│   ├── fixed_urls.json          # 200 fixed Wikipedia URLs
│   ├── corpus.json              # Preprocessed chunks
│   ├── faiss_index.bin          # FAISS vector index
│   ├── questions.json           # 100 generated Q&A pairs
│   ├── results.csv              # Evaluation results
│   ├── ablation_results.csv     # Ablation study results
│   └── evaluation_report.html   # Full HTML report
└── requirements.txt             # Python dependencies
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Or install individually:

```bash
pip install sentence-transformers faiss-cpu rank-bm25 transformers
pip install wikipedia-api beautifulsoup4 nltk rouge-score
pip install gradio pandas numpy tqdm matplotlib seaborn
```

### 2. Run the RAG System (Jupyter Notebook)

Open `hybrid_rag_system.ipynb` in Jupyter or Google Colab and run all cells:

1. **Data Collection**: Collects 500 Wikipedia articles (200 fixed + 300 random)
2. **Preprocessing**: Chunks text into 200-400 tokens with 50-token overlap
3. **Indexing**: Builds FAISS (dense) and BM25 (sparse) indexes
4. **Generation**: Uses Flan-T5-base for answer generation

### 3. Run Evaluation Pipeline

Open `evaluation_pipeline.ipynb` and run all cells:

1. **Question Generation**: Creates 100 Q&A pairs from the corpus
2. **Evaluation**: Computes MRR, ROUGE-L, and Semantic Similarity
3. **Ablation Study**: Compares Dense vs Sparse vs Hybrid
4. **Report**: Generates HTML report with visualizations

### 4. Launch Web Interface

```bash
python app.py
```

Opens a Gradio interface at `http://localhost:7860`

---

## 📊 Evaluation Metrics

### Mandatory Metric: MRR (Mean Reciprocal Rank)

**Why Selected**: MRR measures how quickly the system identifies the correct source document at the URL level. In a RAG system, finding the right Wikipedia article is critical for generating accurate answers.

**Calculation**: MRR = 1/rank, where rank is the position of the first correct URL.

**Interpretation**:
- MRR = 1.0: Correct URL always ranked first (perfect)
- MRR = 0.5: Correct URL typically ranked second
- MRR < 0.2: Retrieval needs significant improvement

### Custom Metric 1: ROUGE-L

**Why Selected**: ROUGE-L measures the Longest Common Subsequence between generated and reference answers. For Wikipedia-based Q&A, factual accuracy is crucial. ROUGE-L captures whether key phrases appear in the correct order.

**Calculation**: Uses LCS to compute Precision, Recall, and F1.

**Interpretation**:
- F1 > 0.7: Excellent factual overlap
- F1 0.4-0.7: Good but may miss some facts
- F1 < 0.4: Poor factual coverage

### Custom Metric 2: Semantic Similarity

**Why Selected**: Semantic similarity captures meaning preservation even when wording differs. Complements ROUGE-L by catching semantically correct but lexically different answers.

**Calculation**: Cosine similarity between sentence embeddings (all-MiniLM-L6-v2).

**Interpretation**:
- Similarity > 0.8: Answers are semantically equivalent
- Similarity 0.5-0.8: Related but may differ in details
- Similarity < 0.5: Significantly different meanings

---

## 🔧 System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Query                                │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Hybrid Retriever                            │
│  ┌─────────────────┐              ┌─────────────────┐           │
│  │ Dense Retrieval │              │ Sparse Retrieval│           │
│  │ (FAISS + MiniLM)│              │     (BM25)      │           │
│  └────────┬────────┘              └────────┬────────┘           │
│           │                                │                     │
│           └────────────┬───────────────────┘                     │
│                        │                                         │
│                        ▼                                         │
│           ┌────────────────────────┐                             │
│           │  Reciprocal Rank Fusion │                            │
│           │   RRF_score = Σ 1/(k+r) │                            │
│           └────────────┬───────────┘                             │
└────────────────────────┼────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Response Generator                             │
│                    (Flan-T5-base)                                │
│                                                                  │
│    [Context from top-N chunks] + [Query] → [Generated Answer]   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📋 Fixed 200 Wikipedia URLs

The `fixed_urls.json` file contains 200 Wikipedia URLs that remain constant across all indexing runs. These URLs cover diverse topics including:

- Science & Technology
- History & Geography
- Arts & Literature
- Sports & Entertainment
- Philosophy & Psychology

The file is automatically generated on first run of `hybrid_rag_system.ipynb`.

---

## 🖥️ Web Interface Features

- **Query Input**: Enter questions about Wikipedia articles
- **Mode Selection**: Choose between Hybrid, Dense-only, or Sparse-only retrieval
- **Top-K Control**: Adjust number of retrieved chunks (1-10)
- **Answer Display**: Generated answer from LLM
- **Sources Panel**: Retrieved chunks with URLs and preview text
- **Scores Table**: RRF, Dense, and Sparse scores for each result
- **Performance Metrics**: Retrieval time, total time

---

## 📈 Ablation Study Results

| Mode   | MRR   | ROUGE-L F1 | Semantic Sim | Avg Time |
|--------|-------|------------|--------------|----------|
| Dense  | X.XXX | X.XXX      | X.XXX        | X.XXXs   |
| Sparse | X.XXX | X.XXX      | X.XXX        | X.XXXs   |
| Hybrid | X.XXX | X.XXX      | X.XXX        | X.XXXs   |

*Results populated after running evaluation_pipeline.ipynb*

---

## 🛠️ Technical Stack

| Component | Technology |
|-----------|------------|
| Embeddings | `all-MiniLM-L6-v2` (Sentence Transformers) |
| Vector DB | FAISS (faiss-cpu) |
| Sparse Retrieval | BM25 (rank-bm25) |
| LLM | Flan-T5-base (Hugging Face Transformers) |
| Web UI | Gradio |
| Evaluation | rouge-score, scikit-learn |

---

## 📝 Requirements

```
sentence-transformers>=2.2.0
faiss-cpu>=1.7.0
rank-bm25>=0.2.2
transformers>=4.30.0
wikipedia-api>=0.6.0
beautifulsoup4>=4.12.0
nltk>=3.8.0
rouge-score>=0.1.2
gradio>=4.0.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
tqdm>=4.65.0
torch>=2.0.0
scikit-learn>=1.3.0
requests>=2.31.0
```

---

## 🚀 Deployment to Hugging Face Spaces

1. Create a new Space on huggingface.co/spaces
2. Upload files: `app.py`, `data/corpus.json`, `requirements.txt`
3. The app will automatically deploy

Link: https://huggingface.co/spaces/kunalpat25/hybrid-rag-system

---

## 👥 Team

- **Assignment**: Conversational AI - Assignment 2
- **Institution**: BITS Pilani
- **Deadline**: 8 February 2026

---

## 📄 License

Educational use only - BITS Pilani Coursework
