from pathlib import Path


SOURCE_PATH = Path(__file__).resolve().parents[1]
DATA_PATH = SOURCE_PATH/"data"
RAW_DATA_PATH = DATA_PATH/"raw"
VLLM_DATA = RAW_DATA_PATH/"vllm-0.10.1"
PROCESSED_DATA_PATH = DATA_PATH/"processed"
