# app.py
import os
import json
import base64
import hashlib
import sys
from flask import Flask, request, jsonify
from google.cloud import storage
from extractors import detect_and_extract, chunk_text_by_sentences
from vertex_client import embed_texts, upsert_vectors, vector_search_query, generate_text

app = Flask(__name__)

BUCKET = os.environ.get("GCS_BUCKET", "YOUR_BUCKET")
PROJECT = os.environ.get("GCP_PROJECT", "YOUR_GCP_PROJECT")
REGION = os.environ.get("VERTEX_REGION", "us-central1")
MAX_BATCH_EMBED = int(os.environ.get("MAX_BATCH_EMBED", "128"))
MAX_CHUNK_WORDS = int(os.environ.get("MAX_CHUNK_WORDS", "700"))
OVERLAP_WORDS = int(os.environ.get("OVERLAP_WORDS", "100"))
GCS_CHUNKS_PREFIX = os.environ.get("GCS_CHUNKS_PREFIX", "chunks")

storage_client = storage.Client()

def file_hash(bytes_data):
    import hashlib
    return hashlib.sha256(bytes_data).hexdigest()

def save_chunk_to_gcs(bucket_name: str, chunk_path: str, text: str):
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(chunk_path)
    blob.upload_from_string(text.encode("utf-8"), content_type="text/plain")
    return f"gs://{bucket_name}/{chunk_path}"

def prepare_records_for_index_and_store(blob_name, bytes_data):
    text = detect_and_extract(blob_name, bytes_data)
    chunks = chunk_text_by_sentences(text, max_words=MAX_CHUNK_WORDS, overlap_words=OVERLAP_WORDS)
    records = []
    content_hash = file_hash(bytes_data)
    for idx, chunk in enumerate(chunks):
        safe_blob_name = blob_name.replace("/", "_")
        chunk_filename = f"{GCS_CHUNKS_PREFIX}/{safe_blob_name}::chunk::{idx}.txt"
        gcs_path = save_chunk_to_gcs(BUCKET, chunk_filename, chunk)
        rec = {
            "id": f"{blob_name}::chunk::{idx}",
            "text": chunk,
            "metadata": {
                "source_gs_path": f"gs://{BUCKET}/{blob_name}",
                "file_name": blob_name.split('/')[-1],
                "folder_path": '/'.join(blob_name.split('/')[:-1]),
                "chunk_index": idx,
                "content_hash": content_hash,
                "gcs_chunk_path": gcs_path
            }
        }
        records.append(rec)
    return records

def process_blob(bucket_name, blob_name):
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.get_blob(blob_name)
    if not blob:
        raise FileNotFoundError(f"Blob {blob_name} not found in {bucket_name}")
    b = blob.download_as_bytes()
    records = prepare_records_for_index_and_store(blob_name, b)
    for i in range(0, len(records), MAX_BATCH_EMBED):
        batch = records[i:i+MAX_BATCH_EMBED]
        texts = [r["text"] for r in batch]
        vectors = embed_texts(texts)
        upsert_payload = []
        for rec, vec in zip(batch, vectors):
            upsert_payload.append({
                "id": rec["id"],
                "vector": vec,
                "metadata": rec["metadata"]
            })
        upsert_vectors(upsert_payload)
    return {"indexed_chunks": len(records)}

@app.route("/pubsub", methods=["POST"])
def pubsub_push():
    envelope = request.get_json()
    if not envelope:
        return ("Bad Request: no JSON", 400)
    message = envelope.get("message", {})
    data = message.get("data")
    if not data:
        return ("Bad Request: no data in message", 400)
    payload = base64.b64decode(data).decode("utf-8")
    try:
        obj = json.loads(payload)
        bucket = obj["bucket"]
        name = obj["name"]
    except Exception:
        return ("Bad Request: payload parse error", 400)
    try:
        res = process_blob(bucket, name)
        return jsonify({"status": "ok", "result": res})
    except Exception as e:
        app.logger.exception("Processing failed")
        return jsonify({"status": "error", "error": str(e)}), 500

@app.route("/health", methods=["GET"])
def health():
    return "ok", 200

@app.route("/search", methods=["POST"])
def search():
    body = request.get_json()
    if not body or "query" not in body:
        return ("Bad Request: missing query", 400)
    query = body["query"]
    k = int(body.get("k", 5))
    q_vec = embed_texts([query])[0]
    res = vector_search_query(q_vec, neighbor_count=k)
    return jsonify(res)

@app.route("/chat", methods=["POST"])
def chat():
    body = request.get_json()
    if not body or "query" not in body:
        return ("Bad Request: missing query", 400)
    query = body["query"]
    k = int(body.get("k", 5))
    q_vec = embed_texts([query])[0]
    vs = vector_search_query(q_vec, neighbor_count=k)
    neighbors = []
    def extract_neighbors(resp_json):
        if "results" in resp_json:
            return resp_json["results"]
        if "responses" in resp_json:
            r = resp_json["responses"]
            if isinstance(r, list) and r and "neighbors" in r[0]:
                return r[0]["neighbors"]
        if "predictions" in resp_json:
            return resp_json["predictions"]
        if "neighbors" in resp_json:
            return resp_json["neighbors"]
        return []
    raw_neighbors = extract_neighbors(vs)
    top_chunks = []
    for n in raw_neighbors:
        dpid = n.get("datapointId") or n.get("id") or (n.get("datapoint") or {}).get("datapointId")
        meta = None
        if "datapoint" in n and isinstance(n["datapoint"], dict):
            meta = n["datapoint"].get("embeddingMetadata", {})
        if not meta and "embeddingMetadata" in n:
            meta = n.get("embeddingMetadata", {})
        if not meta and "datapoint" in n and isinstance(n["datapoint"], dict) and n["datapoint"].get("embeddingMetadata"):
            meta = n["datapoint"].get("embeddingMetadata")
        if not meta:
            meta = n.get("metadata") or {}
        gcs_path = meta.get("gcs_chunk_path")
        snippet = None
        if gcs_path:
            try:
                assert gcs_path.startswith("gs://")
                parts = gcs_path[len("gs://"):].split("/", 1)
                bucket_name = parts[0]
                blob_name = parts[1]
                blob = storage_client.bucket(bucket_name).blob(blob_name)
                snippet = blob.download_as_text()
            except Exception as e:
                app.logger.exception("Failed fetch chunk text")
                snippet = None
        top_chunks.append({"id": dpid, "score": n.get("distance") or n.get("score") or None, "gcs_path": gcs_path, "text": snippet, "metadata": meta})
    prompt_parts = ["You are an assistant. Use ONLY the information provided below to answer. If answer not present, say \"I don't know.\""]
    for i, c in enumerate(top_chunks):
        text_snip = c["text"] or ""
        source_line = c["gcs_path"] or c["metadata"].get("source_gs_path", "<unknown>")
        prompt_parts.append(f"Document {i+1} — {source_line}:\n{text_snip}\n\n")
    prompt_parts.append(f"User question: {query}\nAnswer:")
    prompt = "\n\n".join(prompt_parts)
    gen = generate_text(prompt, max_output_tokens=512, temperature=0.0)
    return jsonify({"generation": gen, "sources": [{"gcs_path": c["gcs_path"], "id": c["id"]} for c in top_chunks]})

def backfill(prefix=""):
    bucket = storage_client.bucket(BUCKET)
    blobs = bucket.list_blobs(prefix=prefix)
    count = 0
    for b in blobs:
        if b.name.endswith('/'):
            continue
        try:
            print("Processing", b.name)
            process_blob(BUCKET, b.name)
            count += 1
        except Exception as e:
            print("Error processing", b.name, e)
    print("Backfill complete. Files processed:", count)

if __name__ == "__main__":
    if "--backfill" in sys.argv:
        pref = ""
        if len(sys.argv) > 2:
            pref = sys.argv[2]
        backfill(pref)
    else:
        port = int(os.environ.get("PORT", 8080))
        app.run(host="0.0.0.0", port=port)
