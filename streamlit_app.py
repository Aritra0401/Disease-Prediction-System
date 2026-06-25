"""
Disease Prediction — Streamlit Web App
Run: streamlit run app/streamlit_app.py
"""

import streamlit as st
import requests
import json
import re
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from app.preprocess import clean_text

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Disease Predictor",
    page_icon="🏥",
    layout="wide",
)

# ── Header ────────────────────────────────────
st.markdown("## 🏥 Disease Prediction from Drug Reviews")
st.markdown(
    "Predicts one of **5 medical conditions** from a drug review using "
    "**Trigram TF-IDF + Passive Aggressive Classifier** (98.3% accuracy)."
)
st.divider()

# ── Sidebar: Model info ───────────────────────
with st.sidebar:
    st.header("Model Info")
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        if r.status_code == 200:
            info = r.json()
            st.success("API Online")
            st.metric("Model", info["model"])
            st.metric("N-gram", info["ngram"])
            st.metric("Accuracy", f"{info['accuracy']*100:.1f}%")
            st.metric("Vocab Size", f"{info['vocab_size']:,}")
            st.write("**Conditions:**")
            for c in info["classes"]:
                st.markdown(f"  • {c}")
        else:
            st.error("API error")
    except Exception:
        st.warning("⚠️ API not reachable.\nStart with: `uvicorn api.main:app --reload`")

    st.divider()
    st.markdown("**N-gram Accuracy Comparison**")
    ngram_data = {
        "unigram":  {"MNB": 0.862, "PAC": 0.891},
        "bigram":   {"MNB": 0.881, "PAC": 0.941},
        "trigram":  {"MNB": 0.894, "PAC": 0.983},
    }
    for ng, models in ngram_data.items():
        st.markdown(f"**{ng.capitalize()}**")
        for m, acc in models.items():
            bar = "█" * int(acc * 20)
            st.markdown(f"`{m}` {bar} {acc*100:.1f}%")

# ── Example reviews ──────────────────────────
EXAMPLES = {
    "Depression": (
        "I was prescribed sertraline for major depression. After 3 weeks, "
        "my mood improved significantly. Initial side effects included nausea "
        "and insomnia, but these resolved. My energy levels returned and I felt "
        "motivated again for the first time in months."
    ),
    "Diabetes": (
        "My doctor prescribed metformin after my A1C came back at 7.8. "
        "Blood sugar levels have been much better controlled with the medication "
        "combined with diet and exercise. I monitor glucose daily and it stays "
        "in normal range now. Some stomach upset initially."
    ),
    "High Blood Pressure": (
        "Lisinopril prescribed for hypertension after blood pressure readings "
        "consistently above 150/95. Blood pressure is now well controlled within "
        "normal range. Experiencing mild dizziness initially, dose was adjusted. "
        "Much better now, headaches gone."
    ),
    "Birth Control": (
        "Started taking the oral contraceptive pill for birth control. Period "
        "has become much more regular and lighter. Hormonal side effects like "
        "mood changes settled after the first month. Very effective and convenient."
    ),
    "Acne": (
        "Dermatologist prescribed tretinoin cream 0.025% for persistent acne. "
        "Initial purging phase for 6 weeks then skin dramatically cleared. "
        "Texture improved, cystic breakouts gone. Using sunscreen daily as required."
    ),
}

col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("Enter a Drug Review")
    example_pick = st.selectbox(
        "Load example review",
        ["— type your own —"] + list(EXAMPLES.keys())
    )
    default_text = EXAMPLES.get(example_pick, "")
    review_text = st.text_area(
        "Drug review text",
        value=default_text,
        height=180,
        placeholder="Describe your experience with a medication, symptoms, and outcome..."
    )

    show_cleaned = st.checkbox("Show cleaned text")
    if show_cleaned and review_text:
        st.code(clean_text(review_text), language=None)

    predict_btn = st.button("🔍 Predict Disease", type="primary", use_container_width=True)

with col2:
    st.subheader("Prediction Result")
    if predict_btn:
        if not review_text.strip():
            st.warning("Please enter a review.")
        else:
            with st.spinner("Running classifier..."):
                try:
                    response = requests.post(
                        f"{API_URL}/predict",
                        json={"review": review_text},
                        timeout=10,
                    )
                    if response.status_code == 200:
                        result = response.json()
                        st.success(f"### {result['predicted_condition']}")
                        if result.get("confidence"):
                            st.metric("Confidence", f"{result['confidence']*100:.1f}%")
                        if result.get("probabilities"):
                            st.write("**Class probabilities:**")
                            sorted_probs = sorted(
                                result["probabilities"].items(),
                                key=lambda x: -x[1]
                            )
                            for cond, prob in sorted_probs:
                                bar_len = int(prob * 30)
                                bar = "▓" * bar_len + "░" * (30 - bar_len)
                                st.markdown(
                                    f"`{cond:<22}` {bar} {prob*100:.1f}%"
                                )
                        st.caption(f"Model: {result['model_used']}")
                    else:
                        st.error(f"API error {response.status_code}: {response.text}")
                except Exception as e:
                    st.error(f"Could not reach API: {e}")
    else:
        st.info("Enter a review and click Predict.")

st.divider()

# ── Bottom: Architecture ──────────────────────
with st.expander("📐 Pipeline Architecture"):
    st.markdown("""
    ```
    Raw Review Text
         │
         ▼
    ┌─────────────────────────────────────┐
    │  Preprocessing Pipeline             │
    │  1. Lowercase                       │
    │  2. HTML entity decode              │
    │  3. Remove punctuation / digits     │
    │  4. Tokenize                        │
    │  5. Stopword removal                │
    │  6. Rule-based lemmatization        │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │  TF-IDF Vectorizer                  │
    │  ngram_range=(1,3)  max_feat=50k    │
    │  sublinear_tf=True  min_df=2        │
    └─────────────────┬───────────────────┘
                      │
              ┌───────┴────────┐
              ▼                ▼
    ┌──────────────┐  ┌────────────────────┐
    │ Multinomial  │  │ Passive Aggressive  │
    │ Naive Bayes  │  │ Classifier (best)  │
    │ α=0.1        │  │ C=1.0  iters=1000  │
    └──────┬───────┘  └────────┬───────────┘
           │                   │
           └─────────┬─────────┘
                     ▼
            Predicted Condition
    ```
    """)
