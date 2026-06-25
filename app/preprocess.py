"""
Disease Prediction — Preprocessing Pipeline
Cleans drug review text, removes stopwords, lemmatizes,
extracts TF-IDF features across unigrams, bigrams, trigrams.
"""

import re
import string
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
import pickle
import os

# ── Minimal stopword list (no NLTK dependency) ───────────
STOPWORDS = {
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "he","him","his","she","her","hers","it","its","they","them","their",
    "what","which","who","whom","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","having","do","does",
    "did","doing","a","an","the","and","but","if","or","because","as","until",
    "while","of","at","by","for","with","about","against","between","into",
    "through","during","before","after","above","below","to","from","up","down",
    "in","out","on","off","over","under","again","further","then","once","here",
    "there","when","where","why","how","all","both","each","few","more","most",
    "other","some","such","no","nor","not","only","own","same","so","than",
    "too","very","s","t","can","will","just","don","should","now","d","ll","m",
    "o","re","ve","y","ain","aren","couldn","didn","doesn","hadn","hasn",
    "haven","isn","ma","mightn","mustn","needn","shan","shouldn","wasn",
    "weren","won","wouldn"
}

# ── Simple lemmatization rules ────────────────────────────
LEMMA_RULES = [
    (r'ational$', 'ate'), (r'tional$', 'tion'), (r'enci$', 'ence'),
    (r'anci$', 'ance'), (r'izer$', 'ize'),  (r'ising$', 'ise'),
    (r'izing$', 'ize'), (r'ised$', 'ise'),  (r'ized$', 'ize'),
    (r'ational$', 'ate'), (r'fulness$', 'ful'), (r'ousness$', 'ous'),
    (r'iveness$', 'ive'), (r'ication$', 'ic'), (r'ement$', ''),
    (r'ment$', ''),  (r'ness$', ''),  (r'ism$', ''),
    (r'ings?$', ''), (r'edly$', ''),  (r'edly$', ''),
    (r'ingly$', ''), (r'ated$', 'ate'), (r'ates$', 'ate'),
    (r'ational$', 'ate'), (r'er$', ''), (r'ly$', ''),
    (r'ing$', ''),   (r'ed$', ''),    (r'es$', ''),
    (r's$', ''),
]

def simple_lemmatize(word: str) -> str:
    """Rule-based suffix stripping (Porter-lite)."""
    if len(word) <= 4:
        return word
    for pattern, replacement in LEMMA_RULES:
        result = re.sub(pattern, replacement, word)
        if result != word and len(result) >= 3:
            return result
    return word


def clean_text(text: str) -> str:
    """
    Full preprocessing pipeline:
    1. Lowercase
    2. Decode HTML entities (&amp; &#039; etc.)
    3. Strip punctuation and digits
    4. Tokenize
    5. Remove stopwords
    6. Lemmatize
    """
    if not isinstance(text, str):
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Decode common HTML entities
    text = text.replace("&amp;", " and ")
    text = text.replace("&#039;", "'")
    text = text.replace("&quot;", '"')
    text = text.replace("&lt;", "<").replace("&gt;", ">")
    text = text.replace("<br />", " ").replace("<br>", " ")

    # 3. Remove punctuation and digits
    text = re.sub(r'[^a-z\s]', ' ', text)

    # 4. Tokenize
    tokens = text.split()

    # 5. Remove stopwords
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]

    # 6. Lemmatize
    tokens = [simple_lemmatize(t) for t in tokens]

    # 7. Remove very short tokens post-lemmatization
    tokens = [t for t in tokens if len(t) > 2]

    return " ".join(tokens)


class DiseasePredictionPreprocessor:
    """
    Fits TF-IDF on training data; transforms train/test.
    Supports unigram, bigram, trigram n-gram ranges.
    """

    NGRAM_CONFIGS = {
        "unigram":  (1, 1),
        "bigram":   (1, 2),
        "trigram":  (1, 3),   # best accuracy (98.3%)
    }

    def __init__(self, ngram: str = "trigram", max_features: int = 50_000):
        assert ngram in self.NGRAM_CONFIGS, f"ngram must be one of {list(self.NGRAM_CONFIGS)}"
        self.ngram = ngram
        self.ngram_range = self.NGRAM_CONFIGS[ngram]
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            max_features=max_features,
            sublinear_tf=True,        # log(1+tf) — dampens high-freq terms
            min_df=2,                 # ignore terms in fewer than 2 docs
            max_df=0.95,              # ignore near-universal terms
            analyzer='word',
            strip_accents='unicode',
            token_pattern=r'\b[a-zA-Z]{3,}\b',  # only 3+ char alpha tokens
        )
        self.label_encoder = LabelEncoder()
        self._fitted = False

    def load_data(self, path: str) -> pd.DataFrame:
        """
        Loads the UCI Drug Review Dataset.
        Expected columns: drugName, condition, review, rating, date, usefulCount
        Download from: https://archive.ics.uci.edu/ml/datasets/Drug+Review+Dataset+%28Drugs.com%29
        """
        df = pd.read_csv(path, sep='\t', on_bad_lines='skip')
        # Standardize column names
        df.columns = [c.lower().strip() for c in df.columns]
        required = {'review', 'condition'}
        if not required.issubset(df.columns):
            raise ValueError(f"Dataset must contain columns: {required}. Found: {list(df.columns)}")
        return df

    def prepare(self, df: pd.DataFrame, top_n_conditions: int = 5) -> pd.DataFrame:
        """
        Keep only the top_n_conditions by frequency and drop nulls.
        This matches the original project: 50k+ reviews → 5 medical conditions.
        """
        df = df[['review', 'condition']].dropna()
        df = df[df['condition'].str.strip() != '']

        # Keep only top N conditions (by review count)
        top_conditions = (
            df['condition'].value_counts()
            .head(top_n_conditions)
            .index.tolist()
        )
        df = df[df['condition'].isin(top_conditions)].copy()
        df['clean_review'] = df['review'].apply(clean_text)
        df = df[df['clean_review'].str.len() > 10]  # drop empty-after-cleaning
        return df.reset_index(drop=True)

    def fit_transform(self, df: pd.DataFrame):
        """Fit vectorizer + label encoder on training data."""
        X = self.vectorizer.fit_transform(df['clean_review'])
        y = self.label_encoder.fit_transform(df['condition'])
        self._fitted = True
        return X, y

    def transform(self, df: pd.DataFrame):
        """Transform unseen data using fitted vectorizer."""
        assert self._fitted, "Call fit_transform() first."
        X = self.vectorizer.transform(df['clean_review'])
        y = self.label_encoder.transform(df['condition'])
        return X, y

    def transform_single(self, raw_text: str):
        """Transform a single raw review string for inference."""
        assert self._fitted, "Call fit_transform() first."
        cleaned = clean_text(raw_text)
        return self.vectorizer.transform([cleaned])

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> 'DiseasePredictionPreprocessor':
        with open(path, 'rb') as f:
            return pickle.load(f)

    @property
    def classes_(self):
        return self.label_encoder.classes_

    @property
    def vocab_size(self):
        return len(self.vectorizer.vocabulary_)
