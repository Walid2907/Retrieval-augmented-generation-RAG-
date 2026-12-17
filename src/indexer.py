from .data_modules import ChunkData
from typing import List, Dict, Set, Tuple
from collections import defaultdict, Counter
from .helpers import tokenize_string
import tqdm
from . import constants
import pickle
import math


# my files ID gonna be it path
class InvertedIndex():
    def __init__(self, chunks: List[ChunkData], stop_words: Set) -> None:
        self.chunks: List[ChunkData] = chunks
        self.index: Dict[str, Set[int]] = defaultdict(set) # a dictionnarie that will map each token with the index of the chunk  that contains it (index of that chunk in the chunks list)
        self.term_frequencies: Dict[int, Counter] = defaultdict(Counter) # map each chunk with all the appearing tokens in it
        self.doc_lengths: Dict[int, int] = defaultdict(int)
        self.stop_words: Set[str] = stop_words
        self.avg_doc_lenght: float = 0.0 # start value
        self.bm25_idf_scores: Dict[str, float] = defaultdict(float)
        self.bm25_tf_scores: Dict[str, Dict[int, float]] = defaultdict(dict)

    def __get_avg_doc_length(self) -> float:
        if not self.doc_lengths:
            return 0.0
        average = 0
        for l in self.doc_lengths.values():
            average += l
        average /= len(self.doc_lengths)
        return average

    def build_bm25_score_dict(self) -> None:
        # for now we only building idf
        for token in self.index:
            for chunk in self.index[token]:
                self.bm25_tf_scores[token][chunk] = self.get_bm25_tf(token, chunk)
            self.bm25_idf_scores[token] = self.get_bm25_idf(token)
    
    def build(self) -> None:
        i = 0
        for chunk in tqdm.tqdm(self.chunks, desc="indexing"):
            tokenized_content = tokenize_string(chunk.content, self.stop_words)
            self.term_frequencies[i].update(tokenized_content)
            self.doc_lengths[i] = len(tokenized_content)
            for token in tokenized_content:
                self.index[token].add(i)
            i += 1
        self.avg_doc_lenght = self.__get_avg_doc_length()
        self.build_bm25_score_dict()

    def get_chunks(self, term) -> Set[int]:
        return self.index[term]
    ## calcule part
    
    def get_bm25_idf(self, term: str) -> float:
        n = len(self.chunks) # number of chunks that we're working with
        df = len(self.get_chunks(term)) # get number of docs that contains the term
        # n - df is how many docs doesn't contain the term
        bm25_idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
        return bm25_idf

    ##### !!!!!!!!!!!!!!!!!!!!!!!!!!! put constants for the k1 and b
    def get_bm25_tf(self, term: str, chunk_index: int, k1: float=1.5, b: float=0.75) -> float:
        doc_length = self.doc_lengths[chunk_index]
        length_norm = 1 - b + b *(doc_length / self.avg_doc_lenght)
        tf = self.term_frequencies[chunk_index][term]
        tf_component = (tf * (k1 + 1)) / (tf + k1 * length_norm)
        return tf_component

    def bm25_search(self, tokens: List[str], limit: int) -> List[Tuple[int, float]]:
        score_dict = defaultdict(float) # this dict will hold a mapping of each chunk with it bm25 value
        for token in tokens:
            idf = self.bm25_idf_scores.get(token)
            if idf == None:
                continue
            for chunk_index, tf in self.bm25_tf_scores[token].items():
                score_dict[chunk_index] += tf * idf
        sorted_score_dict = sorted(score_dict.items(), key=lambda item: item[1], reverse=True)
        results = sorted_score_dict[:limit]
        return results

    def save(self) -> None:
        # create the cache folder is missing first
        constants.PROCESSED_DATA_PATH.mkdir(parents=True, exist_ok=True)
        # save the index first
        with open(constants.INDEX_CACHE_PATH, "wb") as file:
            pickle.dump(self.index, file)
        # save the term frequencies
        with open(constants.TERM_FREQUENCIES_PATH, "wb") as file:
            pickle.dump(self.term_frequencies, file)
        # save the docs lengths
        with open(constants.DOC_LENGTHS_PATH, "wb") as file:
            pickle.dump(self.doc_lengths, file)
        # save the idf scores
        with open(constants.IDF_CACHE_PATH, "wb") as file:
            pickle.dump(self.bm25_idf_scores, file)
        # save the tf scores
        with open(constants.TF_CACHE_PATH, "wb") as file:
            pickle.dump(self.bm25_tf_scores, file)
    
    def load(self) -> None:
        # load index
        with open(constants.INDEX_CACHE_PATH, "rb") as file:
            self.index = pickle.load(file)
        # laod term_freq 
        with open(constants.TERM_FREQUENCIES_PATH, "rb") as file:
            self.term_frequencies = pickle.load(file)
        # load docs length
        with open(constants.DOC_LENGTHS_PATH, "rb") as file:
            self.doc_lengths = pickle.load(file)
        with open(constants.CHUNKS_CACHE_PATH, "rb") as file:
            self.chunks = pickle.load(file)
        with open(constants.IDF_CACHE_PATH, "rb") as file:
            self.bm25_idf_scores = pickle.load(file)
        with open(constants.TF_CACHE_PATH, "rb") as file:
            self.bm25_tf_scores = pickle.load(file)
        self.avg_doc_lenght = self.__get_avg_doc_length()

