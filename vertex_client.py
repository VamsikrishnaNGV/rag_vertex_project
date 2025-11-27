# vertex_client.py
import os
import json
import requests
from typing import List, Dict, Any
from google.oauth2 import service_account
from google.auth.transport.requests import Request
from google.auth import default as google_auth_default

PROJECT_ID = os.environ.get("GCP_PROJECT", "YOUR_GCP_PROJECT")
REGION = os.environ.get("VERTEX_REGION", "us-central1")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", f"publishers/google/models/gemini-embedding-001")
INDEX_RESOURCE = os.environ.get("INDEX_RESOURCE", f"projects/{PROJECT_ID}/locations/{REGION}/indexes/YOUR_INDEX_ID")
INDEX_ENDPOINT_ID = os.environ.get("INDEX_ENDPOINT_ID", "YOUR_INDEX_ENDPOINT_ID")
DEPLOYED_INDEX_ID = os.environ.get("DEPLOYED_INDEX_ID", "YOUR_DEPLOYED_INDEX_ID")
LLM_MODEL = os.environ.get("LLM_MODEL", "publishers/google/models/gemini-1.5-pro")
SERVICE_ACCOUNT_FILE = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", None)

def get_access_token() -> str:
    if SERVICE_ACCOUNT_FILE and os.path.exists(SERVICE_ACCOUNT_FILE):
        creds = service_account.Credentials.from_service_account_file(
            SERVICE_ACCOUNT_FILE, scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        creds.refresh(Request())
        return creds.token
    creds, _ = google_auth_default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    creds.refresh(Request())
    return creds.token

def embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []

    token = get_access_token()
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=utf-8",
    }

    if EMBEDDING_MODEL.startswith("publishers/"):
        endpoint = f"https://{REGION}-aiplatform.googleapis.com/v1/projects/{PROJECT_ID}/locations/{REGION}/{EMBEDDING_MODEL}:predict"
    elif EMBEDDING_MODEL.startswith("projects/"):
        endpoint = f"https://{REGION}-aiplatform.googleapis.com/v1/{EMBEDDING_MODEL}:predict"
    else:
        endpoint = f"https://{REGION}-aiplatform.googleapis.com/v1/projects/{PROJECT_ID}/locations/{REGION}/{EMBEDDING_MODEL}:predict"

    body = {
        "instances": [{"content": t} for t in texts],
        "parameters": {"autoTruncate": True}
    }

    resp = requests.post(endpoint, headers=headers, json=body, timeout=120)
    resp.raise_for_status()
    j = resp.json()

    embeddings = []
    preds = j.get("predictions", [])
    for p in preds:
        emb_obj = None
        if "embeddings" in p and isinstance(p["embeddings"], dict) and "values" in p["embeddings"]:
            emb_obj = p["embeddings"]["values"]
        elif "embedding" in p:
            emb_obj = p["embedding"]
        elif "predicted_embeddings" in p:
            emb_obj = p["predicted_embeddings"]
        else:
            raise ValueError("Unexpected embeddings response format: " + json.dumps(p)[:200])
        embeddings.append(emb_obj)

    return embeddings

def upsert_vectors(records: List[Dict[str, Any]]):
    if not records:
        return {"status": "noop"}

    token = get_access_token()
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=utf-8",
    }

    index = INDEX_RESOURCE
    url = f"https://{REGION}-aiplatform.googleapis.com/v1/{index}:upsertDatapoints"

    datapoints = []
    for r in records:
        dp = {
            "datapointId": r["id"],
            "featureVector": r["vector"],
            "embeddingMetadata": r.get("metadata", {})
        }
        datapoints.append(dp)

    body = {"datapoints": datapoints}
    resp = requests.post(url, headers=headers, json=body, timeout=120)
    resp.raise_for_status()
    try:
        return resp.json()
    except Exception:
        return {"status": "ok"}

def vector_search_query(query_vector: List[float], neighbor_count: int = 5, restricts: List[Dict]=None):
    token = get_access_token()
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=utf-8",
    }

    if not INDEX_ENDPOINT_ID or not DEPLOYED_INDEX_ID:
        raise ValueError("INDEX_ENDPOINT_ID and DEPLOYED_INDEX_ID must be set in env")

    url = f"https://{REGION}-aiplatform.googleapis.com/v1/projects/{PROJECT_ID}/locations/{REGION}/indexEndpoints/{INDEX_ENDPOINT_ID}:findNeighbors"

    query_datapoint = {
        "datapoint": {
            "datapointId": "q-0",
            "featureVector": query_vector
        },
        "neighborCount": neighbor_count
    }
    body = {
        "deployedIndexId": DEPLOYED_INDEX_ID,
        "queries": [query_datapoint]
    }
    if restricts:
        body["queries"][0]["datapoint"]["restricts"] = restricts

    resp = requests.post(url, headers=headers, json=body, timeout=120)
    resp.raise_for_status()
    return resp.json()

def generate_text(prompt: str, max_output_tokens: int = 512, temperature: float = 0.0) -> Dict[str, Any]:
    token = get_access_token()
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=utf-8",
    }

    if LLM_MODEL.startswith("publishers/"):
        endpoint = f"https://{REGION}-aiplatform.googleapis.com/v1/projects/{PROJECT_ID}/locations/{REGION}/{LLM_MODEL}:predict"
    elif LLM_MODEL.startswith("projects/"):
        endpoint = f"https://{REGION}-aiplatform.googleapis.com/v1/{LLM_MODEL}:predict"
    else:
        endpoint = f"https://{REGION}-aiplatform.googleapis.com/v1/projects/{PROJECT_ID}/locations/{REGION}/{LLM_MODEL}:predict"

    body = {
        "instances": [
            {"content": prompt}
        ],
        "parameters": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens
        }
    }

    resp = requests.post(endpoint, headers=headers, json=body, timeout=120)
    resp.raise_for_status()
    return resp.json()
