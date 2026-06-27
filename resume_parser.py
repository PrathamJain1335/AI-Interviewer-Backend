import re
import logging
import os
from pdfminer.high_level import extract_text
from docx import Document
from collections import Counter
from typing import Dict, List, Optional
import warnings

# Disable unnecessary warnings
warnings.filterwarnings("ignore", category=FutureWarning)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# ----------------- Environment Setup ----------------- #
# Ensure a writable Hugging Face cache directory (Windows-compatible)
import tempfile as _tempfile
CACHE_DIR = os.environ.get("HF_HOME", os.path.join(_tempfile.gettempdir(), "hf_cache"))
os.makedirs(CACHE_DIR, exist_ok=True)

os.environ["TRANSFORMERS_CACHE"] = CACHE_DIR
os.environ["HF_HOME"] = CACHE_DIR


# ----------------- Optional Imports ----------------- #
try:
    import torch
except ImportError:
    torch = None

try:
    from transformers import pipeline
except ImportError:
    pipeline = None

# ----------------- Global Pipeline ----------------- #
_NER_PIPELINE: Optional[object] = None
_MODEL_NAME = os.getenv("NER_MODEL", "dslim/bert-base-NER")


def get_ner_pipeline():
    """Lazy-loads and caches the NER model pipeline safely (CPU-only, version-flexible)."""
    global _NER_PIPELINE

    if _NER_PIPELINE is not None:
        return _NER_PIPELINE

    if pipeline is None:
        logger.warning("Transformers not installed — running in regex-only mode.")
        return None

    try:
        logger.info("Loading NER pipeline on CPU...")
        try:
            # ✅ Modern transformers versions (>=4.30)
            _NER_PIPELINE = pipeline(
                "ner",
                model=_MODEL_NAME,
                aggregation_strategy="simple",
                device=-1,  # CPU-only mode
            )
        except TypeError:
            # ✅ Fallback for older transformers versions (<4.30)
            _NER_PIPELINE = pipeline(
                "ner",
                model=_MODEL_NAME,
                device=-1,
            )

        logger.info(f"✅ NER model '{_MODEL_NAME}' loaded successfully.")
    except Exception as e:
        logger.exception("❌ Failed to load NER pipeline: %s", e)
        _NER_PIPELINE = None

    return _NER_PIPELINE


# ------------------ Resume Parser ------------------ #
class ResumeParser:
    """Resume Parser using hybrid NLP + regex pipeline (Space-safe)."""

    def __init__(self):
        self.ner = get_ner_pipeline()

        # --- Precompiled regex patterns ---
        skills = [
            "python", "java", "javascript", "react", "angular", "vue", "django", "flask",
            "sql", "postgresql", "mysql", "mongodb", "docker", "kubernetes", "aws", "azure",
            "machine learning", "deep learning", "nlp", "pytorch", "tensorflow", "git",
            "rest", "fastapi", "spring boot", "c++", "html", "css", "linux", "data analysis"
        ]
        self.skill_pattern = re.compile(r"(?i)\b(" + "|".join(map(re.escape, skills)) + r")\b")

        self.education_pattern = re.compile(
            r"(?i)\b("
            r"b\.?sc|bachelor|bachelor's|ba|b\.a\.|m\.?sc|master|master's|ma|m\.a\.|"
            r"phd|degree|msc|bs|ms"
            r")\b(?:\s*(?:in|of)?\s*[A-Za-z\s&]+?(?=[,.;]|$))?"
        )
        self.experience_pattern = re.compile(
            r"(?i)(\b\d+\s+(?:years?|yrs?|months?|mos?)\b)(?:\s+of\s+experience|\s+experience)?"
        )
        self.job_title_pattern = re.compile(
            r"(?i)(?:Experience|Work Experience|Employment History|Positions Held|"
            r"Job Title:|Position:|Role:)(.*?)(?:Education|Skills|$)", re.DOTALL
        )
        self.single_job_pattern = re.compile(
            r"(?i)(?:\n|^)?([A-Za-z0-9 &\-+/]+?)\s*(?:at|@|—|-|–|—)\s*([A-Za-z0-9 &\-+.]+)(?:\n|$)"
        )
        self.title_label_pattern = re.compile(
            r"(?i)(?:Title|Job Title|Position|Role)[:\s]+([A-Za-z0-9 &\-+/]+)"
        )

    # ----------- File Extraction ----------- #
    def extract_text_from_file(self, file_path: str) -> str:
        if file_path.lower().endswith(".pdf"):
            text = extract_text(file_path)
        elif file_path.lower().endswith(".docx"):
            doc = Document(file_path)
            text = " ".join([p.text for p in doc.paragraphs])
        else:
            raise ValueError("Unsupported file type. Must be .pdf or .docx")
        return self._clean_text(text)

    def _clean_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    # ----------- Entity Extraction ----------- #
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        ner_results = []
        if self.ner:
            try:
                ner_results = self.ner(text)
            except Exception as e:
                logger.warning("NER inference failed, using regex fallback: %s", e)

        # Extract skills
        ner_skills = [e["word"].lower() for e in ner_results if e.get("entity_group") in {"ORG", "MISC"}]
        regex_skills = [m.group(1).lower() for m in self.skill_pattern.finditer(text)]
        all_skills = ner_skills + regex_skills
        skill_counts = Counter(all_skills)
        top_skills = [s for s, _ in skill_counts.most_common(5)]

        education = [
            line.strip() for line in re.split(r"[.\n\r]+", text)
            if self.education_pattern.search(line)
        ]
        experience = self.experience_pattern.findall(text)

        # Extract jobs
        jobs = []
        for section in self.job_title_pattern.findall(text):
            for m in self.single_job_pattern.finditer(section):
                left, right = m.group(1).strip(), m.group(2).strip()
                if re.search(r"(?i)engineer|developer|manager|scientist|analyst|consultant|lead|intern", left):
                    jobs.append(f"{left} at {right}")
                else:
                    jobs.append(f"{right} at {left}")
        for m in self.title_label_pattern.finditer(text):
            jobs.append(m.group(1).strip())

        job_experiences = list(dict.fromkeys(jobs))  # deduplicate

        return {
            "skills": list(skill_counts.keys()),
            "skill_counts": dict(skill_counts),
            "majority_skills": top_skills,
            "education": education,
            "experience": experience,
            "job_experiences": job_experiences,
        }

    # ----------- Scoring ----------- #
    def calculate_score(self, skills, experience, job_experiences) -> int:
        skill_count = len(skills or [])
        total_years = sum(
            int(x.split()[0]) if "year" in x.lower() else int(x.split()[0]) / 12
            for x in experience if x
        )
        job_count = len(job_experiences or [])

        # Weighted components
        score = (
            0.5 * min(skill_count / 20, 1.0) +
            0.3 * min(total_years / 20, 1.0) +
            0.2 * min(job_count / 5, 1.0)
        ) * 100

        # Clamp the score between 0 and 100
        score = max(0, min(round(score), 100))
        return score


    # ----------- Entry Point ----------- #
    def analyze_resume(self, file_path: str) -> dict:
        text = self.extract_text_from_file(file_path)
        entities = self.extract_entities(text)
        score = self.calculate_score(
            entities.get("skills", []),
            entities.get("experience", []),
            entities.get("job_experiences", []),
        )
        return {**entities, "score": score}
