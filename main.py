from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from resume_parser import ResumeParser
from pydantic import BaseModel
from dotenv import load_dotenv
import logging
import tempfile
import uvicorn
import os
import requests

# Load environment variables from .env file
load_dotenv()

# -------------------- CONFIGURATION -------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Ognite Resume Parser API",
    version="1.0.0",
    description="Extracts structured data (skills, experience, education, etc.) from resumes.",
)

# Allow all origins for now (fine for dev / HF Spaces)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------- MODEL INITIALIZATION -------------------- #
try:
    logger.info("Initializing Resume Parser...")
    parser = ResumeParser()
    logger.info("✅ Resume Parser initialized successfully.")
except Exception as e:
    parser = None
    logger.exception("❌ Failed to initialize Resume Parser: %s", e)

# -------------------- ENDPOINTS -------------------- #
@app.get("/health")
async def health_check():
    """Quick status endpoint for Render / HF Spaces health probes."""
    try:
        status = {
            "status": "ok" if parser else "error",
            "model_loaded": parser is not None and getattr(parser, "ner", None) is not None,
            "version": "1.0.0",
        }
        return status
    except Exception as e:
        logger.exception("Health check failed: %s", e)
        raise HTTPException(status_code=500, detail="Service unhealthy")

@app.get("/")
def root():
    """Basic health check."""
    return {"message": "Ognite Resume Parser API is running 🚀"}

@app.post("/parse")
async def parse_resume(file: UploadFile = File(...)):
    """
    Accept a resume file (PDF/DOCX) and return structured data.
    """
    if parser is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please try again later.")

    if not file.filename.lower().endswith((".pdf", ".docx")):
        raise HTTPException(status_code=400, detail="Only PDF and DOCX files are supported.")

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[-1]) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        result = parser.analyze_resume(tmp_path)

        # --- Optional safeguard: Ensure score doesn’t exceed 100%
        if "score" in result:
            result["score"] = min(max(result["score"], 0), 100)

        logger.info("Resume parsed successfully.")
        return {"success": True, "data": result}
    except Exception as e:
        logger.exception("Error parsing resume: %s", e)
        raise HTTPException(status_code=500, detail=f"Error parsing resume: {str(e)}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# -------------------- NEW: Parse via Public URL -------------------- #
class ResumeURL(BaseModel):
    url: str

@app.post("/parse-url")
async def parse_resume_from_url(data: ResumeURL):
    """
    Accept a publicly accessible resume URL (e.g. from Supabase)
    and return structured data.
    """
    if parser is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please try again later.")

    try:
        logger.info(f"Downloading resume from URL: {data.url}")
        r = requests.get(data.url, timeout=20)
        if r.status_code != 200:
            raise HTTPException(status_code=400, detail="Could not download file from URL")

        ext = os.path.splitext(data.url.split("?")[0])[-1]
        if ext.lower() not in (".pdf", ".docx"):
            raise HTTPException(status_code=400, detail="Only PDF and DOCX files are supported.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(r.content)
            tmp_path = tmp.name

        result = parser.analyze_resume(tmp_path)
        if "score" in result:
            result["score"] = min(max(result["score"], 0), 100)

        logger.info("Resume parsed successfully from URL.")
        return {"success": True, "data": result}

    except Exception as e:
        logger.exception("Error parsing resume from URL: %s", e)
        raise HTTPException(status_code=500, detail=f"Error parsing resume from URL: {str(e)}")

    finally:
        if 'tmp_path' in locals() and os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    import os

    port = int(os.getenv("PORT", 5001))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
