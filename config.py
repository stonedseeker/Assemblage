import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "output"
CACHE_DIR = PROJECT_ROOT / ".cache"


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 128  # Process 128 reviews at once for speed
EMBEDDING_DIM = 384

MIN_CLUSTER_SIZE = 15  # Minimum reviews to form a topic
MIN_SAMPLES = 5  # Core point threshold
CLUSTER_SELECTION_EPSILON = 0.0  # 0 = no distance threshold

SIMILARITY_WEIGHT_EMBEDDING = 0.40  # Semantic similarity (most important)
SIMILARITY_WEIGHT_KEYWORD = 0.30    # Keyword overlap
SIMILARITY_WEIGHT_COOCCUR = 0.20    # Co-occurrence in reviews
SIMILARITY_WEIGHT_EDIT = 0.10       # String similarity (least important)

# Merge threshold (0-1 scale, higher = stricter)
TOPIC_MERGE_THRESHOLD = 0.82  # 82% confidence to merge topics

# Embedding similarity threshold for merge candidates
EMBEDDING_SIMILARITY_THRESHOLD = 0.85  # Only check pairs above this

TOP_N_KEYWORDS = 5  # Extract top 5 keywords per topic
KEYPHRASE_NGRAM_RANGE = (1, 3)  # Unigrams to trigrams

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL = "gpt-4o-mini"  # Cheap and fast ($0.15/1M tokens)
LLM_TEMPERATURE = 0.3  # Low temperature for consistent naming
LLM_MAX_TOPICS_PER_CALL = 100  # Batch process topics


TREND_WINDOW_DAYS = 30  # T-30 to T

DB_PATH = PROCESSED_DATA_DIR / "topic_taxonomy.db"

USE_GPU = False  # Set True if CUDA available (10x faster)
N_JOBS = -1  # Use all CPU cores (-1)

LOG_LEVEL = "INFO"
SHOW_PROGRESS_BARS = True

print("Configuration loaded successfully")
print(f"Project root: {PROJECT_ROOT}")
print(f"Database: {DB_PATH}")
print(f"Output directory: {OUTPUT_DIR}")