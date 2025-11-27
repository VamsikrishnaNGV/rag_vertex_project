#!/bin/bash
set -e
PROJECT=YOUR_GCP_PROJECT
REGION=YOUR_REGION
SERVICE=rag-ingest
IMAGE=gcr.io/$PROJECT/$SERVICE:latest

# build & push
docker build -t $IMAGE .
docker push $IMAGE

# deploy to Cloud Run (adjust flags as needed)
gcloud run deploy $SERVICE \
  --image $IMAGE \
  --region $REGION \
  --platform managed \
  --set-env-vars GCP_PROJECT=$PROJECT,GCS_BUCKET=YOUR_BUCKET,VERTEX_REGION=$REGION \
  --service-account YOUR_INGEST_SERVICE_ACCOUNT@${PROJECT}.iam.gserviceaccount.com \
  --memory 2Gi \
  --concurrency 1
