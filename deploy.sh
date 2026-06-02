#!/bin/bash

# ============================================================
# E16 AI Backend — Cloud Run Deploy Script
# Usage: ./deploy.sh
# ============================================================

set -e  # Exit immediately if any command fails

PROJECT_ID="e16-ai-assistant-5982"
REGION="us-central1"
REPO="e16-ai-backend"
SERVICE="e16-ai-service"
IMAGE_TAG="$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/e16-ai:latest"

echo ""
echo "🚀 Starting deployment of E16 AI Backend..."
echo "   Project : $PROJECT_ID"
echo "   Region  : $REGION"
echo "   Service : $SERVICE"
echo "   Image   : $IMAGE_TAG"
echo ""

# Step 1 — Build and push Docker image using Cloud Build
echo "📦 Step 1/2 — Building and pushing Docker image..."
gcloud builds submit \
    --tag "$IMAGE_TAG" \
    --project="$PROJECT_ID" \
    .

echo ""
echo "✅ Image pushed successfully!"
echo ""

# Step 2 — Deploy to Cloud Run
echo "☁️  Step 2/2 — Deploying to Cloud Run..."
gcloud run deploy "$SERVICE" \
    --image "$IMAGE_TAG" \
    --platform managed \
    --region "$REGION" \
    --allow-unauthenticated \
    --memory 512Mi \
    --timeout 60s \
    --project="$PROJECT_ID"

echo ""
echo "✅ Deployment complete!"
echo ""

# Print the live service URL
SERVICE_URL=$(gcloud run services describe "$SERVICE" \
    --platform managed \
    --region "$REGION" \
    --project="$PROJECT_ID" \
    --format="value(status.url)")

echo "🌐 Service URL  : $SERVICE_URL"
echo "🔌 WebSocket URL: wss://$(echo $SERVICE_URL | sed 's|https://||')/llm-websocket"
echo ""
echo "Use the WebSocket URL above in your Retell dashboard."
echo ""
