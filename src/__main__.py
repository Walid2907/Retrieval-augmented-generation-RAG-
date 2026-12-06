import fire
from chunker import ChunkerFather
from indexer import InvertedIndex


class RagCli():
    def __init__(self):
        pass
    
    def index(self, max_chunk_size: int) -> None:
        print(max_chunk_size)
    
    def search(self, query: str, k: int) -> None:
        pass
    
    def search_dataset(self, dataset_path: str, k: int, save_directory: str) -> None:
        pass
    
    def answer(self, query: str, k: int) -> None:
        pass
    
    def answer_dataset(self, student_search_results_path: str, save_directory: str) -> None:
        pass
    
    def evaluate(self, student_search_results_path: str, dataset_path: str) -> None:
        pass

chunker = ChunkerFather(2000)
chunks = chunker.chunker()
indexs = InvertedIndex(chunks)
indexs.build()
print(indexs.index)

# fire.Fire(RagCli)