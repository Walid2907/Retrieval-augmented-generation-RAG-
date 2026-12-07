import fire
import nltk
from typing import Tuple
from chunker import ChunkerFather
from indexer import InvertedIndex
from nltk.corpus import stopwords
from helpers import tokenize_string
from data_modules import ChunkData


class RagCli():
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.chunker = None
        self.chunks: List[ChunkData] = []
        self.indexer_obj = None
        nltk.download('stopwords')
    
    def index(self, max_chunk_size: int) -> None:
        print("start indexing")
        self.chunker = ChunkerFather(max_chunk_size)
        self.chunks = self.chunker.chunker()
        self.indexer_obj = InvertedIndex(self.chunks, self.stop_words)
        self.indexer_obj.build()
        self.indexer_obj.save()
        print("done indexing")
    
    def search(self, query: str, k: int=5) -> None:
        print("searching relevent chunks to the query")
        self.indexer_obj = InvertedIndex(self.chunks, self.stop_words)
        self.indexer_obj.load()
        tokens = tokenize_string(query, self.stop_words)
        results: Tuple[ChunkData, float] = self.indexer_obj.bm25_search(tokens, k)
        i = 0
        for chunk, score in results:
            print(f"i. {score} - {chunk.file_path}: {chunk.content}")
    
    def search_dataset(self, dataset_path: str, k: int, save_directory: str) -> None:
        pass
    
    def answer(self, query: str, k: int) -> None:
        pass
    
    def answer_dataset(self, student_search_results_path: str, save_directory: str) -> None:
        pass
    
    def evaluate(self, student_search_results_path: str, dataset_path: str) -> None:
        pass





# results = indexs.bm25_search(["walid"], 5)
# for chunk, score in results:
#     print(chunk.file_path)
#     print(score)
# print(indexs.chunks[1])
# print(indexs.term_frequencies[indexs.chunks[1]])

fire.Fire(RagCli)