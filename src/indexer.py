from nltk.stem import PorterStemmer
from data_modules import ChunkData
from typing import List, Dict
from collections import defaultdict, Counter
from pathlib import Path
import nltk
import string
from nltk.corpus import stopwords


# my files ID gonna be it path
class InvertedIndex():
    def __init__(self, chunks: List[ChunkData]) -> None:
        self.chunks: List[ChunkData] = chunks
        # self.docmap: Dict[Path, str] = {} # a dictionnari that will map each file path with it content (to be checked)
        self.index: Dict[str, int] = defaultdict(set) # a dictionnarie that will map each token with the index of the chunk  that contains it (index of that chunk in the chunks list)
        self.stemmer = PorterStemmer()
        nltk.download('stopwords')
        self.stop_words = set(stopwords.words('english'))

    def build(self) -> None:
        for i, chunk in enumerate(self.chunks):
            tokenized_content = self.__tokenize_string(chunk.content)
            for token in tokenized_content:
                self.index[token].add(i)
    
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

