import numpy as np

def extract_features(text):

    words = text.split()

    avg_word_length = np.mean([len(w) for w in words])

    sentence_count = text.count(".") + 1

    return [
        len(text),
        len(words),
        avg_word_length,
        sentence_count
    ]