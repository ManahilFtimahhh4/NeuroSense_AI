from fastapi import FastAPI

app = FastAPI(title="NeuroSense AI API", version="0.1.0")

@app.get("/health")
def health():
    return {
        "project": "NeuroSense AI",
        "status": "ok",
        "message": "Backend is running; sensor and CV ingestion are next milestones.",
    }
