from pathlib import Path


SOURCE_PATH = Path(__file__).resolve().parents[1]
DATA_PATH = SOURCE_PATH/"data"
RAW_DATA_PATH = DATA_PATH/"raw"
VLLM_DATA = RAW_DATA_PATH/"vllm-0.10.1"
###################################################### required processed folder
PROCESSED_DATA_PATH = DATA_PATH/"processed"
CHUNKS_CACHE_PATH = PROCESSED_DATA_PATH/"chunks.pkl"
INDEX_CACHE_PATH = PROCESSED_DATA_PATH/"index.pkl"
TERM_FREQUENCIES_PATH = PROCESSED_DATA_PATH/"term_frequencies.pkl"
DOC_LENGTHS_PATH = PROCESSED_DATA_PATH/"doc_lengths.pkl"
IDF_CACHE_PATH = PROCESSED_DATA_PATH/"idf.pkl"
TF_CACHE_PATH = PROCESSED_DATA_PATH/"tf.pkl"
###################################################### Cache
CACHE_PATH = SOURCE_PATH/"cache"