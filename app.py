"""
Tiny FastAPI backend. Serves the UI and exposes one endpoint: POST /api/review.
Run it with ./run.sh (it starts on http://localhost:4455).
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()  # read GROQ_API_KEY / GEMINI_API_KEY from .env

from agent import run_pipeline, active_provider, extract_id_fields  # noqa: E402
from extract import text_from_upload                      # noqa: E402
from mock_data import SAMPLE_DEED, SAMPLE_IDS            # noqa: E402

app = FastAPI(title="SMSF / Trust Onboarding Agent")

HERE = Path(__file__).parent
STATIC = HERE / "static"


class ReviewRequest(BaseModel):
    deed_text: str
    id_docs: list[dict] = []


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/sample")
def sample():
    """Give the UI the sample deed + IDs for the 'Load sample' button."""
    return {"deed_text": SAMPLE_DEED, "id_docs": SAMPLE_IDS}


@app.get("/api/health")
def health():
    return {"ok": True, "provider": active_provider()}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    """Accept a deed file (PDF/DOCX/TXT/MD) and return its extracted text."""
    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        return JSONResponse({"error": "File too large (max 10 MB)."}, status_code=400)
    try:
        text = text_from_upload(file.filename, data)
    except Exception as e:
        return JSONResponse({"error": f"Could not read file: {e}"}, status_code=400)
    if not text.strip():
        return JSONResponse(
            {"error": "No text found. If it's a scanned PDF, it needs OCR (out of scope for this demo)."},
            status_code=400,
        )
    return {"filename": file.filename, "chars": len(text), "text": text}


@app.post("/api/extract-id")
async def extract_id(file: UploadFile = File(...)):
    """Read an uploaded ID document and return {doc_type, full_name, dob}
    so the UI can auto-populate an identity row."""
    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        return JSONResponse({"error": "File too large (max 10 MB)."}, status_code=400)
    try:
        text = text_from_upload(file.filename, data)
        if not text.strip():
            return JSONResponse(
                {"error": "No text found (a photo/scan would need a vision model)."},
                status_code=400,
            )
        return extract_id_fields(text)
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)


@app.post("/api/review")
def review(req: ReviewRequest):
    if not req.deed_text.strip():
        return JSONResponse({"error": "Please paste a trust deed first."}, status_code=400)
    try:
        return run_pipeline(req.deed_text, req.id_docs)
    except Exception as e:  # keep the demo friendly: surface the reason
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)


# serve the how-it-works doc too, if present
app.mount("/static", StaticFiles(directory=STATIC), name="static")


if __name__ == "__main__":
    import uvicorn
    # Local default is 127.0.0.1:4455. Cloud hosts set $PORT (and need 0.0.0.0),
    # so HOST/PORT are overridable via env.
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "4455"))
    uvicorn.run("app:app", host=host, port=port, reload=False)
