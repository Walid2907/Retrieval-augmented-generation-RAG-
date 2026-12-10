from data_modules import ChunkData
from typing import List, Dict
from collections import defaultdict, Counter
from pathlib import Path
from helpers import tokenize_string
import tqdm
import constants
import pickle
import math


# my files ID gonna be it path
class InvertedIndex():
    def __init__(self, chunks: List[ChunkData], stop_words) -> None:
        self.chunks: List[ChunkData] = chunks
        # self.docmap: Dict[Path, str] = {} # a dictionnari that will map each file path with it content (to be checked)
        self.index: Dict[str, ChunkData] = defaultdict(set) # a dictionnarie that will map each token with the index of the chunk  that contains it (index of that chunk in the chunks list)
        self.term_frequencies: Dict[ChunkData, Counter] = defaultdict(Counter) # map each chunk with all the appearing tokens in it
        self.doc_lengths: Dict[ChunkData, int] = defaultdict(dict)
        self.stop_words = stop_words
        self.avg_doc_lenght = self.__get_avg_doc_length()

    def __get_avg_doc_length(self) -> float:
        if not self.doc_lengths:
            return 0.0
        average = 0
        for l in self.doc_lengths.values():
            average += l
        average /= len(self.doc_lengths)
        return average

    def build(self) -> None:
        for chunk in tqdm.tqdm(self.chunks, desc="indexing"):
            tokenized_content = tokenize_string(chunk.content, self.stop_words)
            self.term_frequencies[chunk].update(tokenized_content)
            self.doc_lengths[chunk] = len(tokenized_content)
            for token in tokenized_content:
                self.index[token].add(chunk)
        self.avg_doc_lenght = self.__get_avg_doc_length()

    def get_chunks(self, term) -> List[ChunkData]:
        return self.index[term]
    
    def get_bm25_idf(self, term: str) -> float:
        n = len(self.chunks) # number of chunks that we're working with
        df = len(self.get_chunks(term)) # get number of docs that contains the term
        # n - df is how many docs doesn't contain the term
        bm25_idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
        return bm25_idf
    ##### !!!!!!!!!!!!!!!!!!!!!!!!!!! put constants for the k1 and b
    def get_bm25_tf(self, term: str, chunk: ChunkData, k1: float=1.5, b: float=0.75) -> float:
        doc_length = self.doc_lengths[chunk]
        length_norm = 1 - b + b *(doc_length / self.avg_doc_lenght)
        tf = self.term_frequencies[chunk][term]
        tf_component = (tf * (k1 + 1)) / (tf + k1 * length_norm)
        return tf_component
    
    def get_bm25_score(self, chunk: ChunkData, term: str) -> float:
        tf = self.get_bm25_tf(term, chunk)
        idf = self.get_bm25_idf(term)
        return tf * idf
    
    def bm25_search(self, tokens: List[str], limit: int) -> List:
        score_dict = defaultdict(float) # this dict will hold a mapping of each chunk with it bm25 value
        docs = set() # all the docs that contain any of the query tokens
        for token in tokens:
            docs.update(self.index[token])
        # docs are the chunks and d is chunk
        for d in docs:
            for token in tokens:
                score_dict[d] += round(self.get_bm25_score(d, token), 2)
        sorted_score_dict = sorted(score_dict.items(), key=lambda item: item[1], reverse=True)
        results = sorted_score_dict[:limit]
        return results

    def save(self) -> None:
        # create the cache folder is missing first
        constants.CACHE_PATH.mkdir(parents=True, exist_ok=True)
        # save the index first
        with open(constants.INDEX_CACHE_PATH, "wb") as file:
            pickle.dump(self.index, file)
        # save the term frequencies
        with open(constants.TERM_FREQUENCIES_PATH, "wb") as file:
            pickle.dump(self.term_frequencies, file)
        # save the docs lengths
        with open(constants.DOC_LENGTHS_PATH, "wb") as file:
            pickle.dump(self.doc_lengths, file)
    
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
        self.avg_doc_lenght = self.__get_avg_doc_length()
            
    
    def __tokenize_string(self, content: str) -> List[str]:
        final_tokens = []
        # remove puctiation and move all to lower case and split
        cleaned_str = content.lower().translate(str.maketrans("", "", string.punctuation)).split()
        # remove stop words
        for token in cleaned_str:
            if token in self.stop_words:
                continue
            else:
                final_tokens.append(self.stemmer.stem(token))
        return final_tokens

