# RAG Pipeline with Vertex AI Vector Search (GCS chunk storage)

## Overview
This repository contains a production-minded Retrieval-Augmented Generation (RAG) pipeline that:
- Ingests `.pdf` / `.docx` / `.txt` files from nested folders in a Google Cloud Storage (GCS) bucket.
- Extracts text, splits into chunks, stores chunk text files in GCS (Option 2).
- Generates embeddings via Vertex AI embeddings models (REST API).
- Indexes vectors into Vertex AI Vector Search using `upsertDatapoints`.
- Provides endpoints to `search` (vector retrieval) and `chat` (RAG generation using Gemini).

The code is serverless-ready (Cloud Run) and can be run locally for testing using a service account JSON.

---
## High-Level Design (HLD)
Components:
- **GCS**: stores original documents and generated chunk text files under a `chunks/` prefix.
- **Cloud Run**: a Flask app (`app.py`) that exposes:
  - `/pubsub` (POST) — Pub/Sub push endpoint for ingestion.
  - `/search` (POST) — embed query + vector search.
  - `/chat` (POST) — embed query -> retrieve top-k -> fetch chunk texts from GCS -> call Gemini LLM -> return answer + sources.
  - Backfill CLI: `python app.py --backfill prefix`
- **Vertex AI**:
  - Embedding model (EMBEDDING_MODEL) for `embed_texts`.
  - Vertex Vector Search Index (`INDEX_RESOURCE`) for upserts and `INDEX_ENDPOINT_ID`/`DEPLOYED_INDEX_ID` for retrieval.
  - Gemini / LLM model for generation (`LLM_MODEL`).
- **Pub/Sub**: GCS notifications -> push to Cloud Run `/pubsub`.
- **IAM / Service Account**: service account with `storage.objectViewer` and Vertex index permissions.

---
## Low-Level Design (LLD)
1. **Ingestion flow (backfill or Pub/Sub)**
   - Download file from GCS.
   - Extract text (pdfplumber for PDFs, python-docx for DOCX).
   - Chunk text into sentence-based chunks (configurable size and overlap).
   - Store each chunk as a text file in GCS: `gs://{BUCKET}/{GCS_CHUNKS_PREFIX}/{file_safe}::chunk::{idx}.txt`
   - Batch-embed chunks via Vertex embedding endpoint.
   - Upsert datapoints to Vertex Index (`datapointId`, `featureVector`, `embeddingMetadata`).
2. **Retrieval**
   - Embed user query.
   - Call IndexEndpoint `findNeighbors` (deployed index id) to get nearest neighbors.
   - Use `gcs_chunk_path` in metadata to fetch chunk texts from GCS for prompt assembly.
3. **RAG / Generation**
   - Build prompt with top-k chunks + user query (system instruction to avoid hallucination).
   - Call Gemini model via REST predict endpoint.
   - Return generated text and the associated chunk `gcs` paths as citations.

---
## Files in this repo
- `Dockerfile` - container recipe for Cloud Run.
- `requirements.txt` - python deps.
- `app.py` - main Flask app + ingestion + search + chat endpoints + backfill.
- `extractors.py` - PDF/DOCX extractors and chunker.
- `vertex_client.py` - Vertex REST integrations (embeddings, upsert, findNeighbors, generate).
- `backfill.py` - simple wrapper to call backfill.
- `cloudbuild.yaml` - Cloud Build sample.
- `deploy.sh` - sample deploy script using gcloud (edit envs).

---
## Environment variables (set in Cloud Run or locally)
- `GCP_PROJECT` - your GCP project id
- `GCS_BUCKET` - bucket containing documents (also used to store chunks)
- `VERTEX_REGION` - Vertex region (e.g. us-central1)
- `EMBEDDING_MODEL` - e.g., publishers/google/models/gemini-embedding-001
- `INDEX_RESOURCE` - e.g., projects/123/locations/us-central1/indexes/0123456789
- `INDEX_ENDPOINT_ID` - the IndexEndpoint resource id used for findNeighbors
- `DEPLOYED_INDEX_ID` - the deployed index id under the endpoint
- `LLM_MODEL` - e.g., publishers/google/models/gemini-1.5-pro
- `GOOGLE_APPLICATION_CREDENTIALS` - path to SA JSON when running locally (optional)
- `GCS_CHUNKS_PREFIX` - where chunk texts will be stored (default: chunks)
- `MAX_BATCH_EMBED` - batch size for embeddings (default: 128)
- `MAX_CHUNK_WORDS` - approx words per chunk (default: 700)
- `OVERLAP_WORDS` - overlap words between chunks (default: 100)

---
## Quickstart (local)
1. Clone this repo to your machine / VS Code.
2. Create a Python 3.11 venv and install requirements:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Set environment variables (example):
   ```bash
   export GOOGLE_APPLICATION_CREDENTIALS="/path/to/sa.json"
   export GCP_PROJECT="my-project"
   export GCS_BUCKET="my-test-bucket"
   export VERTEX_REGION="us-central1"
   export EMBEDDING_MODEL="publishers/google/models/gemini-embedding-001"
   export INDEX_RESOURCE="projects/my-project/locations/us-central1/indexes/0123456789"
   export INDEX_ENDPOINT_ID="0123456789"
   export DEPLOYED_INDEX_ID="0123456789"
   export LLM_MODEL="publishers/google/models/gemini-1.5-pro"
   ```
4. Run a backfill for a test prefix:
   ```bash
   python app.py --backfill test-prefix/
   ```
5. Start server locally:
   ```bash
   python app.py
   ```
6. Test endpoints:
   ```bash
   curl -X POST http://localhost:8080/search -H "Content-Type: application/json" -d '{"query":"What does document X say?", "k":5}'
   curl -X POST http://localhost:8080/chat -H "Content-Type: application/json" -d '{"query":"Explain the contract terms", "k":3}'
   ```

---
## Production notes, security & costs
- **Auth**: use Workload Identity for Cloud Run. Avoid storing SA JSON in container.
- **Pub/Sub push**: configure push to Cloud Run with OIDC token or protect endpoint with IAM.
- **Costs**: embedding + LLM calls are primary costs. Batch embeddings to reduce call overhead.
- **Rate limits**: add exponential backoff on failures. Monitor quotas in Cloud Console.
- **Indexing strategy**: for very large backfills consider Vertex batch index ingestion (not streaming `upsertDatapoints`).
- **Data retention**: chunk files in GCS can be lifecycle-managed (move to cold storage after N days).

---
## Extending & next steps
- Add a reranker (cross-encoder) to improve retrieval precision.
- Add logging to BigQuery for ingestion metrics & cost analysis.
- Add a simple frontend (React) chat UI that calls `/chat`.
- Add PII redaction before indexing.

---
## Known limitations
- The Vertex REST response shapes vary between models/versions; you may need to adapt parsing in `vertex_client.py`.
- The code assumes `findNeighbors` returns embedding metadata under common paths; adjust if response differs.

---
If you want, I can:
- Generate Terraform to create the index and endpoint.
- Produce a Cloud Run deploy script using Workload Identity.
- Swap REST calls to use `google-cloud-aiplatform` SDK.
