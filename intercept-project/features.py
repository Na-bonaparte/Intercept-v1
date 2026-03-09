import re
from typing import Dict, Any
import numpy as np
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from collections import Counter

# Ensure basic NLTK resources are downloaded
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

def extract_text_features(text: str) -> Dict[str, float]:
    """
    Extract linguistic and stylistic features from the input text 
    to help classify if it's AI-generated or human-written.
    """
    if not text.strip():
        return {
            "text_length": 0,
            "avg_word_length": 0,
            "avg_sentence_length": 0,
            "type_token_ratio": 0,
            "punctuation_density": 0,
            "burstiness": 0,
            "uppercase_ratio": 0,
        }

    # Basic tokenization
    sentences = sent_tokenize(text)
    words = word_tokenize(text)
    
    # Filter out punctuation from words for some metrics
    alphanumeric_words = [w for w in words if w.isalnum()]
    
    # Lengths
    num_chars = len(text)
    num_words = len(alphanumeric_words)
    num_sentences = len(sentences)
    
    # Ratios
    avg_word_length = sum(len(w) for w in alphanumeric_words) / num_words if num_words > 0 else 0
    avg_sentence_length = num_words / num_sentences if num_sentences > 0 else 0
    
    # Lexical Diversity (Type-Token Ratio)
    unique_words = set(w.lower() for w in alphanumeric_words)
    type_token_ratio = len(unique_words) / num_words if num_words > 0 else 0
    
    # Punctuation Density
    punctuations = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
    num_punctuations = sum(1 for char in text if char in punctuations)
    punctuation_density = num_punctuations / num_chars if num_chars > 0 else 0
    
    # Burstiness (Variance of sentence lengths)
    sentence_lengths = [len(word_tokenize(s)) for s in sentences]
    burstiness = np.var(sentence_lengths) if len(sentence_lengths) > 1 else 0.0

    # Formatting/Casing
    uppercase_chars = sum(1 for char in text if char.isupper())
    uppercase_ratio = uppercase_chars / num_chars if num_chars > 0 else 0

    return {
        "text_length": float(num_chars),
        "avg_word_length": float(avg_word_length),
        "avg_sentence_length": float(avg_sentence_length),
        "type_token_ratio": float(type_token_ratio),
        "punctuation_density": float(punctuation_density),
        "burstiness": float(burstiness),
        "uppercase_ratio": float(uppercase_ratio),
    }

if __name__ == "__main__":
    # Quick test
    sample_text = "This is a test sentence. It has some words! Could it be AI generated? We will see."
    print("Features extracted:", extract_text_features(sample_text))
