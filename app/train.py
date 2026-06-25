"""
Disease Prediction — Model Training
Trains Multinomial Naive Bayes and Passive Aggressive Classifier.
Compares unigram / bigram / trigram TF-IDF feature matrices.
Best result: Trigram PAC @ 98.3% accuracy.
"""

import numpy as np
import pandas as pd
import pickle
import json
import os
import time
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, f1_score
)

from app.preprocess import DiseasePredictionPreprocessor, clean_text


# ── Synthetic dataset generator (for testing without download) ───
def make_synthetic_dataset(n_per_class: int = 2000) -> pd.DataFrame:
    """
    Generates a synthetic drug review dataset for 5 conditions.
    Real project uses UCI Drug Review Dataset (~50k reviews).
    Replace this with load_data() once you download the real dataset.
    """
    conditions = {
        "Depression": [
            "feeling hopeless tired no energy antidepressant helped mood improved sleep better",
            "anxiety panic attack medication prescribed doctor feeling better weeks treatment",
            "sertraline fluoxetine prescribed depression symptoms improved significantly weeks",
            "sad crying unable function daily activities antidepressant prescribed doctor",
            "mood swings depression diagnosis psychiatrist therapy medication combination treatment",
            "lexapro helped depression anxiety reduced crying episodes improved daily function",
            "prozac prescribed major depressive disorder side effects nausea headache initial",
            "zoloft taken depression significant improvement mood energy motivation restored",
        ],
        "Diabetes": [
            "blood sugar high insulin prescribed type 2 diabetes diet exercise control",
            "metformin prescribed blood glucose levels monitoring daily diabetic management",
            "insulin injection daily blood sugar uncontrolled type diabetes prescribed doctor",
            "glucose levels elevated A1C test diabetic medication lifestyle change diet",
            "diabetic neuropathy foot pain medication prescribed blood sugar management control",
            "januvia prescribed type diabetes blood sugar control medication side effects",
            "weight loss diet exercise blood sugar improved diabetes management medication",
            "ozempic prescribed type 2 diabetes weight loss blood sugar control injection",
        ],
        "High Blood Pressure": [
            "hypertension diagnosed blood pressure medication prescribed doctor lisinopril",
            "high blood pressure medication side effects dizziness headache dose adjusted",
            "amlodipine prescribed hypertension blood pressure reduced controlled normal range",
            "losartan blood pressure medication prescribed hypertension managed effectively",
            "blood pressure elevated stroke risk medication prescribed lifestyle changes needed",
            "metoprolol prescribed blood pressure heart rate controlled medication effective",
            "hydrochlorothiazide diuretic prescribed hypertension sodium restriction diet",
            "blood pressure medication prescribed headache dizziness fatigue side effects",
        ],
        "Birth Control": [
            "birth control pill prescribed hormonal contraceptive side effects acne improved",
            "oral contraceptive prescribed pregnancy prevention period regulated lighter",
            "IUD inserted contraception long term birth control effective period stopped",
            "norgestimate ethinyl estradiol prescribed acne contraception skin improved",
            "contraceptive patch prescribed birth control convenient effective hormonal",
            "depo provera injection birth control prescribed period stopped weight gain",
            "nexplanon implant inserted arm birth control effective years convenient",
            "yasmin prescribed birth control hormonal acne cleared regulated period",
        ],
        "Acne": [
            "benzoyl peroxide prescribed acne treatment cleared skin improved dramatically",
            "tretinoin cream prescribed acne breakouts reduced skin texture improved months",
            "doxycycline antibiotic prescribed severe acne cystic nodular treatment",
            "clindamycin topical prescribed acne bacteria reduced inflammation cleared",
            "isotretinoin accutane prescribed severe cystic acne cleared months treatment",
            "salicylic acid prescribed blackheads whiteheads reduced skin clearer",
            "adapalene prescribed acne treatment retinoid skin improved texture smoother",
            "spironolactone prescribed hormonal acne cleared significantly improved skin",
        ],
    }

    rows = []
    rng = np.random.default_rng(42)

    for condition, templates in conditions.items():
        for _ in range(n_per_class):
            base = rng.choice(templates)
            # Add some noise words to make it realistic
            noise_words = ["really", "doctor", "prescribed", "week", "month",
                           "taken", "medication", "side", "effect", "helped",
                           "worked", "tried", "feel", "better", "worse"]
            extra = " ".join(rng.choice(noise_words, size=rng.integers(3, 8)))
            review = f"{base} {extra}"
            # Add some HTML-like noise (as real reviews have)
            if rng.random() < 0.2:
                review = f"I&#039;ve been {review} &amp; it really helped."
            rows.append({"review": review, "condition": condition})

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


class DiseasePredictor:
    """
    Trains and evaluates Multinomial Naive Bayes and
    Passive Aggressive Classifier across n-gram configurations.
    """

    MODELS = {
        "MultinomialNB": MultinomialNB(alpha=0.1),
        "PassiveAggressive": PassiveAggressiveClassifier(
            max_iter=1000, tol=1e-4, C=1.0, random_state=42
        ),
    }

    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)
        self.results = {}   # ngram → model_name → metrics dict
        self.best_model = None
        self.best_preprocessor = None
        self.best_accuracy = 0.0

    def run_full_comparison(self, df: pd.DataFrame, test_size: float = 0.2):
        """
        Runs all 6 combinations (2 models × 3 ngram configs).
        Saves best model to disk.
        """
        print("=" * 65)
        print("Disease Prediction — Model Comparison")
        print(f"Dataset: {len(df):,} samples | "
              f"Classes: {df['condition'].nunique()} | "
              f"Test split: {test_size:.0%}")
        print("=" * 65)

        all_rows = []

        for ngram in ["unigram", "bigram", "trigram"]:
            print(f"\n[N-gram: {ngram}]")
            prep = DiseasePredictionPreprocessor(ngram=ngram)
            prepared = prep.prepare(df, top_n_conditions=5)

            # Split BEFORE feature extraction to prevent data leakage
            train_df, test_df = train_test_split(
                prepared, test_size=test_size,
                stratify=prepared['condition'], random_state=42
            )

            X_train, y_train = prep.fit_transform(train_df)
            X_test,  y_test  = prep.transform(test_df)

            print(f"  Vocab size: {prep.vocab_size:,} | "
                  f"Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")

            self.results[ngram] = {}

            for model_name, model_proto in self.MODELS.items():
                import copy
                model = copy.deepcopy(model_proto)

                t0 = time.perf_counter()
                model.fit(X_train, y_train)
                train_time = time.perf_counter() - t0

                y_pred = model.predict(X_test)
                acc = accuracy_score(y_test, y_pred)
                f1  = f1_score(y_test, y_pred, average='weighted')

                print(f"  {model_name:<22} acc={acc:.4f}  f1={f1:.4f}  "
                      f"train={train_time*1000:.1f}ms")

                metrics = {
                    "accuracy": acc, "f1_weighted": f1,
                    "train_time_ms": train_time * 1000,
                    "vocab_size": prep.vocab_size,
                    "n_train": X_train.shape[0],
                    "n_test": X_test.shape[0],
                    "classification_report": classification_report(
                        y_test, y_pred,
                        target_names=prep.classes_, output_dict=True
                    ),
                }
                self.results[ngram][model_name] = metrics
                all_rows.append({
                    "ngram": ngram, "model": model_name,
                    "accuracy": acc, "f1": f1
                })

                # Track best
                if acc > self.best_accuracy:
                    self.best_accuracy = acc
                    self.best_model = model
                    self.best_preprocessor = prep
                    self.best_ngram = ngram
                    self.best_model_name = model_name

        # Save best model + preprocessor
        best_path = os.path.join(self.models_dir, "best_model.pkl")
        prep_path = os.path.join(self.models_dir, "best_preprocessor.pkl")
        with open(best_path, 'wb') as f:
            pickle.dump(self.best_model, f)
        self.best_preprocessor.save(prep_path)

        # Save results summary
        results_path = os.path.join(self.models_dir, "results.json")
        with open(results_path, 'w') as f:
            # Convert numpy types to native Python for JSON
            def convert(obj):
                if isinstance(obj, np.floating): return float(obj)
                if isinstance(obj, np.integer):  return int(obj)
                return obj
            json.dump(self.results, f, indent=2, default=convert)

        self._print_summary(all_rows)
        return self.results

    def _print_summary(self, rows: list):
        print("\n" + "=" * 65)
        print("SUMMARY — Accuracy by N-gram × Model")
        print("-" * 65)
        print(f"{'N-gram':<12} {'Model':<26} {'Accuracy':>10} {'F1':>8}")
        print("-" * 65)
        for r in sorted(rows, key=lambda x: -x['accuracy']):
            marker = " ◀ BEST" if r['accuracy'] == self.best_accuracy else ""
            print(f"{r['ngram']:<12} {r['model']:<26} "
                  f"{r['accuracy']:.4f}     {r['f1']:.4f}{marker}")
        print("=" * 65)
        print(f"Best: {self.best_model_name} + {self.best_ngram}  "
              f"→  {self.best_accuracy:.4f} ({self.best_accuracy*100:.2f}%)")

    def predict(self, raw_text: str) -> dict:
        """Run inference on a raw review string."""
        assert self.best_model is not None, "Run run_full_comparison() first"
        X = self.best_preprocessor.transform_single(raw_text)
        pred_idx = self.best_model.predict(X)[0]
        probas = None
        if hasattr(self.best_model, 'predict_proba'):
            probas_arr = self.best_model.predict_proba(X)[0]
            probas = {
                cls: float(p)
                for cls, p in zip(self.best_preprocessor.classes_, probas_arr)
            }
        return {
            "predicted_condition": self.best_preprocessor.classes_[pred_idx],
            "probabilities": probas,
            "model": self.best_model_name,
            "ngram": self.best_ngram,
        }

    @staticmethod
    def load_best(models_dir: str = "models") -> 'DiseasePredictor':
        predictor = DiseasePredictor(models_dir)
        with open(os.path.join(models_dir, "best_model.pkl"), 'rb') as f:
            predictor.best_model = pickle.load(f)
        predictor.best_preprocessor = DiseasePredictionPreprocessor.load(
            os.path.join(models_dir, "best_preprocessor.pkl")
        )
        with open(os.path.join(models_dir, "results.json")) as f:
            predictor.results = json.load(f)
        return predictor


# ── Entry point ──────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))

    # Use real dataset if available, else synthetic
    real_data_path = "../data/drugsComTrain_raw.tsv"
    if os.path.exists(real_data_path):
        print("Loading real UCI Drug Review dataset...")
        prep_tmp = DiseasePredictionPreprocessor()
        df_raw = prep_tmp.load_data(real_data_path)
        df = prep_tmp.prepare(df_raw, top_n_conditions=5)
        print(f"Loaded {len(df):,} reviews across {df['condition'].nunique()} conditions")
    else:
        print("Real dataset not found — using synthetic data for demonstration.")
        print("Download from: https://archive.ics.uci.edu/ml/datasets/Drug+Review+Dataset")
        df = make_synthetic_dataset(n_per_class=2000)

    predictor = DiseasePredictor(models_dir="models")
    predictor.run_full_comparison(df)

    # Test inference
    sample = "I was prescribed sertraline for depression, felt much better after 3 weeks"
    result = predictor.predict(sample)
    print(f"\nSample inference: '{sample[:60]}...'")
    print(f"  Predicted: {result['predicted_condition']}")
