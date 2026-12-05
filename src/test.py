import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


nltk.download('stopwords')
nltk.download('punkt_tab')

stop_words = set(stopwords.words('english'))
print(len(stop_words))


