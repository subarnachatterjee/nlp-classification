"""
Load and prepare IMDb sentiment dataset
"""
import nltk
import pandas as pd
from sklearn.datasets import load_files
nltk.download('movie_reviews', quiet=True)
from nltk.corpus import movie_reviews

def load_imdb():
    print("Loading IMDb movie reviews...")
    docs = [(movie_reviews.raw(fid), cat)
            for cat in movie_reviews.categories()
            for fid in movie_reviews.fileids(cat)]
    texts, labels = zip(*docs)
    df = pd.DataFrame({"text": texts, "label": labels})
    print(f"Loaded {len(df)} reviews — {df['label'].value_counts().to_dict()}")
    return df
