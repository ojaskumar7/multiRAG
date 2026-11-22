from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = str(PROJECT_ROOT / "data")
PERSIST_DIR = str(PROJECT_ROOT / "faiss_store")

EXCLUDED_FILES = (
    str(PROJECT_ROOT / "data" / "Excel" / "weatherHistory.xlsx"),
)

DEFAULT_TOP_K = 5
DEFAULT_LLM_MODEL = "gemma4:e2b"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
