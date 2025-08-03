import re
import string
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# Ensure NLTK resources are available locally
try:
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("wordnet", quiet=True)
    nltk.download("stopwords", quiet=True)
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words("english"))

def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove punctuation
    text = re.sub(r"[^\w\s]", "", text)
    text = "".join(char for char in text if char not in string.punctuation)
    
    # Tokenize and lemmatize
    tokens = text.split()
    clean_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    
    return " ".join(clean_tokens)
