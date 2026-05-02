from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
STORAGE_DIR = ROOT_DIR / "storage"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OPENAI_MODEL = "gpt-5.2"

CHUNK_SIZE = 850
CHUNK_OVERLAP = 160
VECTOR_TOP_K = 8
BM25_TOP_K = 8
RERANK_TOP_K = 5
