from nltk.stem import PorterStemmer
from data_modules import ChunkData
from typing import List, Dict
from collections import defaultdict, Counter
from collections import Counter
from pathlib import Path
import nltk
from nltk.corpus import stopwords



class InvertedIndex():
    def __init__(self, chunks: List[ChunkData]) -> None:
        self.chunks: List[ChunkData] = chunks
        self.docmap: Dict[Path, str] = {} # a dictionnari that will map each file path with it content
        self.index: Dict[str, Path] = defaultdict(set) # a dictionnarie that will map each token with the files that contains it
        self.stemmer = PorterStemmer()
        nltk.download('stopwords')
        self.stop_words = set(stopwords.words('english'))
    
    def __add_document(self, doc_path, content) -> None:
        pass
    
    def __tokenize_string(content: str) -> List[str]:
        final_tokens = []
        # remove puctiation and move all to lower case and split
        cleaned_str = query.lower().translate(str.maketrans("", "", string.punctuation)).split()
        # remove stop words
        for token in cleaned_str:
            if token in self.stop_words:
                continue
            else:
                final_tokens.append(stemmer.stem(token))
        return final_tokens

