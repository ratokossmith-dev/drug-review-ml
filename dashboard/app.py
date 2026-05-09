import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
from nltk.corpus import stopwords

# ── Page Configuration ────────────────────────────────────────
st.set_page_config(
    page_title="Drug Recommendation System",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
    <style>
    .stApp { font-family: 'Segoe UI', sans-serif; }
    .title-box {
        background: linear-gradient(135deg, #1a73e8, #0d47a1);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .title-box h1 { color: white !important; margin: 0; }
    .title-box p  { color: rgba(255,255,255,0.9) !important; margin: 0.5rem 0 0 0; }
    .metric-card {
        background: #1e3a5f;
        padding: 1.2rem;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3);
        text-align: center;
        border-left: 5px solid #60a5fa;
    }
    .metric-card h2 { color: #7dd3fc !important; margin: 0 0 0.3rem 0; }
    .metric-card p  { color: #e2e8f0 !important; margin: 0; font-size: 0.9rem; }
    .drug-card {
        background: #1e3a5f;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3);
        margin-bottom: 1rem;
        border-left: 5px solid #34a853;
    }
    .drug-card h4 { color: #7dd3fc !important; font-size: 1.1rem; margin: 0 0 0.5rem 0; }
    .drug-card p  { color: #e2e8f0 !important; margin: 0.2rem 0; font-size: 0.95rem; }
    .review-card {
        background: #1e3a5f;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 3px solid #60a5fa;
        color: #e2e8f0 !important;
        font-size: 0.9rem;
        line-height: 1.5;
    }
    .condition-badge {
        display: inline-block;
        padding: 0.5rem 1.2rem;
        border-radius: 20px;
        font-weight: bold;
        font-size: 1rem;
        margin: 0.5rem 0;
    }
    .depression    { background: #1a3a6e; color: #7dd3fc; }
    .diabetes      { background: #14532d; color: #86efac; }
    .bloodpressure { background: #7f1d1d; color: #fca5a5; }
    </style>
""", unsafe_allow_html=True)

# ── Load Models and Data ──────────────────────────────────────
@st.cache_resource
def load_models():
    with open('../models/tuned_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('../models/tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    with open('../models/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    return model, tfidf, le

@st.cache_data
def load_data():
    return pd.read_csv('../data/preprocessed_drug_reviews.csv')

model, tfidf, le = load_models()
df         = load_data()
stop_words = set(stopwords.words('english'))

# ── Confidence threshold ──────────────────────────────────────
# If model is less than this sure, we reject the prediction
CONFIDENCE_THRESHOLD = 70.0

# ── Text Cleaning ─────────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'&#?\w+;', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

# ── Real word check ───────────────────────────────────────────
def is_real_word(word):
    vowels = set('aeiou')
    word   = word.lower()
    if len(word) < 2:
        return False
    if not any(c in vowels for c in word):
        return False
    streak = 0
    for c in word:
        if c not in vowels:
            streak += 1
            if streak > 4:
                return False
        else:
            streak = 0
    return True

# ── Input validation ──────────────────────────────────────────
def validate_input(text):
    words = text.strip().split()

    if not text.strip():
        return False, "Please enter your symptoms before analysing."

    if len(text.strip()) < 10:
        return False, "Please provide more detail. Try describing how you feel, for example: I feel tired and dizzy."

    real = [w for w in words if is_real_word(w)]
    real_ratio = len(real) / len(words) if words else 0

    if real_ratio < 0.5:
        return False, "The input does not appear to contain valid symptom descriptions. Please describe your symptoms in clear English."

    healthy_phrases = [
        'i feel healthy', 'i am healthy', 'feeling healthy',
        'i am fine', 'i feel fine', 'i am well', 'i feel well',
        'i am good', 'i feel good', 'no symptoms', 'nothing wrong',
        'perfectly fine', 'perfectly healthy', 'feeling good',
        'i feel happy', 'i am happy', 'feeling happy'
    ]
    if any(p in text.lower() for p in healthy_phrases) and len(words) < 8:
        return False, "No symptoms detected. The patient appears to be in good health. Please enter specific symptoms if any exist."

    return True, ""

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Drug Recommendation System")
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    This system uses Machine Learning to:
    - Predict patient conditions
    - Recommend suitable drugs
    - Show real patient reviews
    """)
    st.markdown("---")
    st.markdown("### Model Performance")
    st.markdown("Accuracy: 96.84%")
    st.markdown("Algorithm: Logistic Regression")
    st.markdown("Training Data: 11,155 reviews")
    st.markdown("---")
    st.markdown("### Conditions Covered")
    st.markdown("- Depression")
    st.markdown("- Diabetes, Type 2")
    st.markdown("- High Blood Pressure")
    st.markdown("---")
    st.markdown("### How to Use")
    st.markdown("""
    1. Describe patient symptoms clearly
    2. Be as specific as possible
    3. Click Analyse and Recommend
    """)
    st.markdown("---")
    st.markdown("### Confidence Threshold")
    st.markdown(f"Results are only shown when the model is at least **{CONFIDENCE_THRESHOLD:.0f}%** confident. Anything below this is considered too uncertain to recommend.")

# ── Main Title ────────────────────────────────────────────────
st.markdown("""
    <div class="title-box">
        <h1>Drug Recommendation System</h1>
        <p>AI-powered drug recommendations based on patient reviews</p>
    </div>
""", unsafe_allow_html=True)

# ── Top Metrics ───────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown('<div class="metric-card"><h2>13,944</h2><p>Total Reviews</p></div>',
                unsafe_allow_html=True)
with col2:
    st.markdown('<div class="metric-card"><h2>96.84%</h2><p>Test Accuracy</p></div>',
                unsafe_allow_html=True)
with col3:
    st.markdown('<div class="metric-card"><h2>3</h2><p>Conditions</p></div>',
                unsafe_allow_html=True)
with col4:
    st.markdown(f'<div class="metric-card"><h2>{CONFIDENCE_THRESHOLD:.0f}%</h2><p>Min Confidence</p></div>',
                unsafe_allow_html=True)

st.markdown("---")

# ── Prediction Section ────────────────────────────────────────
st.markdown("## Patient Symptom Analysis")
st.markdown("Describe the patient symptoms below for a drug recommendation:")

user_input = st.text_area(
    label="Patient Symptoms",
    placeholder="e.g. I have been feeling very sad and hopeless, losing interest in daily activities, trouble sleeping and low energy...",
    height=150,
    label_visibility="collapsed"
)

predict_btn = st.button("Analyse and Recommend", type="primary", use_container_width=True)

if predict_btn:

    # ── Step 1: Validate input ────────────────────────────────
    is_valid, message = validate_input(user_input)
    if not is_valid:
        st.error(message)
        st.stop()

    # ── Step 2: Clean and predict ─────────────────────────────
    cleaned    = clean_text(user_input)
    vectorized = tfidf.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    probs      = model.predict_proba(vectorized)[0]
    condition  = le.inverse_transform([prediction])[0]
    confidence = max(probs) * 100

    # ── Step 3: Confidence check ──────────────────────────────
    if confidence < CONFIDENCE_THRESHOLD:
        st.error(
            f"The symptoms described do not clearly match any of the three conditions "
            f"in this system (confidence: {confidence:.1f}%). "
            f"Please describe your symptoms in more detail or consult a medical professional."
        )
        st.markdown("**Tip:** Try including specific symptoms such as:")
        st.markdown("- For Depression: sadness, hopelessness, loss of interest, sleep problems")
        st.markdown("- For Diabetes: frequent urination, excessive thirst, blurred vision, fatigue")
        st.markdown("- For High Blood Pressure: headaches, dizziness, chest pain, shortness of breath")
        st.stop()

    # ── Step 4: Show results ──────────────────────────────────
    st.markdown("---")
    st.markdown("## Results")
    st.markdown(f"Analysis Confidence: **{confidence:.1f}%**")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### Predicted Condition")
        badge_class = (
            "depression"    if "Depression" in condition else
            "diabetes"      if "Diabetes"   in condition else
            "bloodpressure"
        )
        st.markdown(
            f'<div class="condition-badge {badge_class}">{condition}</div>',
            unsafe_allow_html=True
        )

        st.markdown("### Confidence Levels")
        for i, cls in enumerate(le.classes_):
            st.progress(float(probs[i]), text=f"{cls}: {probs[i]*100:.1f}%")

        st.markdown("---")
        st.markdown(
            "**Disclaimer:** This system is for informational purposes only. "
            "Always consult a qualified medical professional before taking any medication."
        )

    with col2:
        st.markdown("### Top Recommended Drugs")

        condition_df = df[df['condition'] == condition].copy()
        drug_stats   = condition_df.groupby('drugName').agg(
            avg_rating   = ('rating',      'mean'),
            review_count = ('review',      'count'),
            useful_count = ('usefulCount', 'sum')
        ).reset_index()

        drug_stats = drug_stats[drug_stats['review_count'] >= 3]
        drug_stats = drug_stats.sort_values(
            by=['avg_rating', 'useful_count'], ascending=False
        ).head(5)

        for _, row in drug_stats.iterrows():
            st.markdown(f"""
                <div class="drug-card">
                    <h4>{row['drugName']}</h4>
                    <p>Average Rating: {row['avg_rating']:.1f} / 10</p>
                    <p>{int(row['review_count'])} patient reviews
                    | {int(row['useful_count'])} found helpful</p>
                </div>
            """, unsafe_allow_html=True)

    # ── Patient Reviews ───────────────────────────────────────
    st.markdown("---")
    st.markdown("### What Patients Are Saying")

    top_drug       = drug_stats.iloc[0]['drugName']
    sample_reviews = condition_df[
        condition_df['drugName'] == top_drug
    ].sort_values('usefulCount', ascending=False).head(3)

    for _, rev in sample_reviews.iterrows():
        st.markdown(f"""
            <div class="review-card">
                <b>{rev['drugName']}</b>
                | Rating: {rev['rating']}/10
                | {int(rev['usefulCount'])} found helpful
                <br><br>
                {str(rev['review'])[:350]}...
            </div>
        """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
    <div style="text-align:center; color:#94a3b8; font-size:0.85rem; padding:1rem">
        Drug Recommendation System | Built with Machine Learning |
        Limkokwing University of Creative Technology
    </div>
""", unsafe_allow_html=True)