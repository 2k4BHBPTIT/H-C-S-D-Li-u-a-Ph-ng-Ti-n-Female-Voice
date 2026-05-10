import os

markdown_content = """# AI Agent Instructions: Advanced Female Voice Retrieval System (V2)

## 1. Context & Role
You are an expert AI Audio Engineer. You are building a production-grade Speaker Verification and Retrieval system using Deep Learning embeddings and the FAISS vector engine.

## 2. Updated Technical Stack (Ref: System Update 2026-05)
- **Preprocessing:** VAD (Voice Activity Detection) + Signal Normalization.
- **Embedding Model:** ECAPA-TDNN (Pre-trained model from SpeechBrain or HuggingFace).
- **Features:** 192-dimensional Speaker Embeddings.
- **Vector Search Engine:** FAISS (Facebook AI Similarity Search).
- **Similarity Metric:** Cosine Similarity.
- **Metadata Storage:** MongoDB.

## 3. Implementation Workflow

### Step 1: Intelligent Preprocessing
- **VAD:** Implement Voice Activity Detection (using `webrtcvad` or `silero-vad`) to remove silence/background noise.
- **Normalize:** Apply peak normalization or LUFS normalization to ensure consistent volume across 500 files.

### Step 2: Deep Feature Extraction (ECAPA-TDNN)
- Replace MFCCs with **192D Speaker Embeddings**.
- Use the **ECAPA-TDNN** architecture to extract robust speaker identity vectors.
- Process audio in 5s segments as per the dataset requirement.

### Step 3: High-Speed Indexing (FAISS)
- **Index Construction:** Build a FAISS index (e.g., `IndexFlatIP` for inner product/cosine similarity) to store the 192D vectors.
- **Persistence:** Save the FAISS index to disk (`.index` file) for rapid loading.

### Step 4: Hybrid Storage (MongoDB)
- Store file metadata (filename, original path, VAD stats) in MongoDB.
- Map the MongoDB `_id` to the FAISS `index_id` for synchronized retrieval.

### Step 5: Advanced Search
- **Input:** New female voice audio.
- **Process:** Run VAD -> Normalize -> ECAPA-TDNN (Extract 192D vector).
- **Query:** Perform a FAISS search to find the Top 5 nearest neighbors using Cosine Similarity.

## 4. Coding Standards
- **Modular Design:** `preprocess.py`, `embedding_model.py`, `faiss_engine.py`.
- **Optimization:** Use GPU acceleration for FAISS if available.
- **Scalability:** Ensure the system handles 500+ files with sub-millisecond latency.
"""

with open("INSTRUCTIONS_V2.md", "w", encoding="utf-8") as f:
    f.write(markdown_content)

print("File INSTRUCTIONS_V2.md has been generated.")