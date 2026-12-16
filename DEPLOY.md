# Deploying to Google Cloud Run

Cloud Run runs the Docker container and gives you a public HTTPS link. Ollama needs a GPU server, so for the cloud version the app uses a **hosted LLM through an OpenAI-compatible API**. Groq has a free tier and serves Llama 3.1. The embeddings and ChromaDB still run inside the container.

## 1. Get an LLM API key
Create a free key at https://console.groq.com (or use an OpenAI key).

## 2. Set up Google Cloud (one time)
1. Create a project at https://console.cloud.google.com. New accounts get free credits, and Cloud Run has a free monthly tier.
2. Install the gcloud CLI: https://cloud.google.com/sdk/docs/install
3. Log in and select the project:
   ```bash
   gcloud auth login
   gcloud config set project YOUR_PROJECT_ID
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
   ```

## 3. Deploy
From the project folder:
```bash
gcloud run deploy shopnest-support \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --set-env-vars LLM_PROVIDER=openai,OPENAI_MODEL=llama-3.1-8b-instant,OPENAI_BASE_URL=https://api.groq.com/openai/v1,OPENAI_API_KEY=YOUR_GROQ_KEY
```
Cloud Build builds the Docker image and Cloud Run serves it. At the end you'll get a URL like `https://shopnest-support-xxxx.a.run.app`. Open it to use the chat page, or add `/docs` for the API.

For a real deployment, store the key in **Secret Manager** instead of an environment variable:
```bash
echo -n "YOUR_GROQ_KEY" | gcloud secrets create groq-key --data-file=-
gcloud run deploy shopnest-support --source . --region asia-south1 --allow-unauthenticated --memory 2Gi \
  --set-env-vars LLM_PROVIDER=openai,OPENAI_MODEL=llama-3.1-8b-instant,OPENAI_BASE_URL=https://api.groq.com/openai/v1 \
  --set-secrets OPENAI_API_KEY=groq-key:latest
```

## 4. Check it
```bash
curl https://YOUR-URL/health
curl -X POST https://YOUR-URL/chat -H "Content-Type: application/json" -d '{"message": "What is your return policy?"}'
```

## Notes
- Cloud Run's file system resets when an instance restarts, so tickets and returns created in the cloud demo don't persist. That's fine for a demo. For production, use Firestore or Cloud SQL.
- To avoid charges, delete the service when you're done: `gcloud run services delete shopnest-support --region asia-south1`.
- Put the live URL in the README and on your CV once it works.
