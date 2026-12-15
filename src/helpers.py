import nltk
import string
from typing import List, Set
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords


stemmer = PorterStemmer()
def tokenize_string(content: str, stop_words: Set) -> List[str]:
    final_tokens = []
    # remove puctiation and move all to lower case and split
    cleaned_str = content.lower().translate(str.maketrans(string.punctuation, " " * len(string.punctuation))).split()
    # remove stop words
    for token in cleaned_str:
        if token in stop_words or len(token) <= 2:
            continue
        else:
            final_tokens.append(stemmer.stem(token))
    return final_tokens
    