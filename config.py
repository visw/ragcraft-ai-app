import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base directory of the project (rag_app1)
BASE_DIR = Path(__file__).resolve().parent

# API Configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Data & Chunking Parameters
PDF_PATH = str(BASE_DIR / "HR-Policy.pdf")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Model Parameters
EMBEDDING_MODEL = "gemini-embedding-2"
LLM_MODEL = "gemini-3.5-flash-lite"
TOP_K_RESULTS = 3
