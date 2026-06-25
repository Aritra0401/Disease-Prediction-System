"""
Disease Prediction — Test Suite
Tests for preprocessing, model training, and inference pipeline.
"""

import pytest
import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from app.preprocess import (
    clean_text, simple_lemmatize,
    DiseasePredictionPreprocessor, STOPWORDS
)


# ─────────────────────────────────────────────
# TEXT CLEANING TESTS
# ─────────────────────────────────────────────

def test_clean_text_lowercase():
    assert clean_text("DEPRESSION Medication") == clean_text("depression medication")


def test_clean_text_removes_html_entities():
    result = clean_text("I&#039;ve been &amp; feeling better")
    assert "&#039;" not in result
    assert "&amp;" not in result


def test_clean_text_removes_punctuation():
    result = clean_text("feeling better! really, truly.")
    assert "!" not in result
    assert "," not in result
    assert "." not in result


def test_clean_text_removes_stopwords():
    result = clean_text("i am feeling the better now with this medication")
    tokens = result.split()
    for sw in ["i", "am", "the", "with", "this"]:
        assert sw not in tokens


def test_clean_text_removes_digits():
    result = clean_text("took 500mg for 3 weeks")
    assert "500" not in result
    assert "3" not in result


def test_clean_text_empty_string():
    assert clean_text("") == ""


def test_clean_text_none():
    assert clean_text(None) == ""


def test_clean_text_returns_string():
    assert isinstance(clean_text("some review text"), str)


def test_clean_text_min_token_length():
    # tokens shorter than 3 chars should be dropped
    result = clean_text("an in at to")
    # after stopword removal, should be empty or very short
    tokens = result.split()
    assert all(len(t) >= 3 for t in tokens)


# ─────────────────────────────────────────────
# LEMMATIZATION TESTS
# ─────────────────────────────────────────────

def test_lemmatize_ing():
    result = simple_lemmatize("running")
    # "running" → strip "ing" → "runn" (3+ chars, accepted)
    assert len(result) >= 3


def test_lemmatize_short_word_unchanged():
    # words <= 4 chars should not be modified
    assert simple_lemmatize("the") == "the"
    assert simple_lemmatize("run") == "run"


def test_lemmatize_returns_string():
    assert isinstance(simple_lemmatize("prescribed"), str)


# ─────────────────────────────────────────────
# PREPROCESSOR TESTS
# ─────────────────────────────────────────────

@pytest.fixture
def small_df():
    """Minimal 4-class dataset for fast tests."""
    rows = []
    for condition, texts in {
        "Depression":        ["prescribed antidepressant depression improved mood energy"],
        "Diabetes":          ["metformin blood sugar glucose controlled insulin prescribed"],
        "High Blood Pressure": ["lisinopril hypertension blood pressure controlled headache"],
        "Birth Control":     ["oral contraceptive pill hormonal regulated period effective"],
    }.items():
        for _ in range(30):
            rows.append({"review": texts[0], "condition": condition})
    return pd.DataFrame(rows)


def test_preprocessor_fit_transform_shape(small_df):
    prep = DiseasePredictionPreprocessor(ngram="unigram")
    df_prepared = prep.prepare(small_df, top_n_conditions=4)
    X, y = prep.fit_transform(df_prepared)
    assert X.shape[0] == len(df_prepared)
    assert len(y) == len(df_prepared)


def test_preprocessor_vocab_nonempty(small_df):
    prep = DiseasePredictionPreprocessor(ngram="unigram")
    df_prepared = prep.prepare(small_df, top_n_conditions=4)
    prep.fit_transform(df_prepared)
    assert prep.vocab_size > 0


def test_preprocessor_classes_count(small_df):
    prep = DiseasePredictionPreprocessor(ngram="unigram")
    df_prepared = prep.prepare(small_df, top_n_conditions=4)
    prep.fit_transform(df_prepared)
    assert len(prep.classes_) == 4


def test_preprocessor_transform_single(small_df):
    prep = DiseasePredictionPreprocessor(ngram="unigram")
    df_prepared = prep.prepare(small_df, top_n_conditions=4)
    prep.fit_transform(df_prepared)
    X = prep.transform_single("prescribed medication depression improved")
    assert X.shape[0] == 1


def test_preprocessor_trigram(small_df):
    prep = DiseasePredictionPreprocessor(ngram="trigram")
    df_prepared = prep.prepare(small_df, top_n_conditions=4)
    X_tri, _ = prep.fit_transform(df_prepared)
    prep_uni = DiseasePredictionPreprocessor(ngram="unigram")
    X_uni, _ = prep_uni.fit_transform(df_prepared)
    # Trigram vocab should be >= unigram vocab
    assert prep.vocab_size >= prep_uni.vocab_size


def test_preprocessor_persistence(tmp_path, small_df):
    prep = DiseasePredictionPreprocessor(ngram="unigram")
    df_prepared = prep.prepare(small_df, top_n_conditions=4)
    prep.fit_transform(df_prepared)
    path = str(tmp_path / "prep.pkl")
    prep.save(path)
    loaded = DiseasePredictionPreprocessor.load(path)
    assert loaded.vocab_size == prep.vocab_size
    assert list(loaded.classes_) == list(prep.classes_)


def test_prepare_filters_top_conditions(small_df):
    # Add a rare condition
    rare = pd.DataFrame([{"review": "rare condition drug review", "condition": "RareDisease"}] * 5)
    df_all = pd.concat([small_df, rare], ignore_index=True)
    prep = DiseasePredictionPreprocessor()
    df_prepared = prep.prepare(df_all, top_n_conditions=4)
    assert "RareDisease" not in df_prepared['condition'].unique()
    assert len(df_prepared['condition'].unique()) == 4


# ─────────────────────────────────────────────
# MODEL TRAINING TESTS
# ─────────────────────────────────────────────

def test_model_trains_and_predicts(small_df, tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from app.train import DiseasePredictor
    predictor = DiseasePredictor(models_dir=str(tmp_path / "models"))
    predictor.run_full_comparison(small_df, test_size=0.2)
    # Best accuracy should be > 0
    assert predictor.best_accuracy > 0.0
    # Saved files should exist
    assert os.path.exists(str(tmp_path / "models" / "best_model.pkl"))
    assert os.path.exists(str(tmp_path / "models" / "best_preprocessor.pkl"))


def test_predict_returns_known_class(small_df, tmp_path):
    from app.train import DiseasePredictor
    predictor = DiseasePredictor(models_dir=str(tmp_path / "models"))
    predictor.run_full_comparison(small_df, test_size=0.2)
    result = predictor.predict("prescribed antidepressant feeling better mood improved")
    assert result["predicted_condition"] in predictor.best_preprocessor.classes_


def test_results_dict_has_all_ngrams(small_df, tmp_path):
    from app.train import DiseasePredictor
    predictor = DiseasePredictor(models_dir=str(tmp_path / "models"))
    predictor.run_full_comparison(small_df, test_size=0.2)
    for ngram in ["unigram", "bigram", "trigram"]:
        assert ngram in predictor.results


def test_results_dict_has_both_models(small_df, tmp_path):
    from app.train import DiseasePredictor
    predictor = DiseasePredictor(models_dir=str(tmp_path / "models"))
    predictor.run_full_comparison(small_df, test_size=0.2)
    for ngram in predictor.results:
        assert "MultinomialNB" in predictor.results[ngram]
        assert "PassiveAggressive" in predictor.results[ngram]
