from pathlib import Path


SOURCE_PATH = Path(__file__).resolve().parents[1]
DATA_PATH = SOURCE_PATH/"data"
RAW_DATA_PATH = DATA_PATH/"raw"
VLLM_DATA = RAW_DATA_PATH/"vllm-0.10.1"
PROCESSED_DATA_PATH = DATA_PATH/"processed"
###################################################### Cache
CACHE_PATH = SOURCE_PATH/"cache"
INDEX_CACHE_PATH = CACHE_PATH/"index.pkl"
TERM_FREQUENCIES_PATH = CACHE_PATH/"term_frequencies.pkl"
DOC_LENGTHS_PATH = CACHE_PATH/"doc_lengths.pkl"
CHUNKS_CACHE_PATH = CACHE_PATH/"chunks.pkl"
IDF_CACHE_PATH = CACHE_PATH/"idf.pkl"
TF_CACHE_PATH = CACHE_PATH/"tf.pkl"