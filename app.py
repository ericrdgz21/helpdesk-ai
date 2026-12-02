
import streamlit as st
import pandas as pd
from pathlib import Path
from io import StringIO

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F3F6FC;
    color: #172B4D;
}

header {
    background-color: transparent !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1150px;
}

/* Main Header */

.hero {
    background: linear-gradient(120deg, #102A56, #1769AA);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 40px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #DCEBFF;
    font-size: 17px;
    margin-bottom: 0;
}

/* Section Headers */

.section-title {
    color: #15345C;
    font-size: 23px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 12px;
}

/* Metric Cards */

div[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #DFE7F2;
    box-shadow: 0 3px 10px rgba(20, 50, 90, 0.05);
}

div[data-testid="stMetricLabel"] {
    color: #62748B;
}

div[data-testid="stMetricValue"] {
    color: #1769AA;
    font-weight: 750;
}

/* Input Box */

.stTextArea textarea {
    background-color: white !important;
    color: #172B4D !important;
    border: 1px solid #CBD7E6 !important;
    border-radius: 12px !important;
    font-size: 16px !important;
    padding: 15px !important;
}

.stTextArea textarea:focus {
    border: 2px solid #2878C7 !important;
    box-shadow: 0 0 0 2px rgba(40, 120, 199, 0.12);
}

/* Buttons */

.stButton > button {
    background: linear-gradient(90deg, #1769AA, #2878C7);
    color: white;
    border: none;
    border-radius: 10px;
    height: 50px;
    font-size: 16px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #104F87;
    color: white;
    border: none;
}

/* Prediction Card */

.prediction-card {
    background-color: white;
    border: 2px solid #B9D7F5;
    border-radius: 15px;
    padding: 25px;
    margin-top: 15px;
    box-shadow: 0 4px 14px rgba(20, 50, 90, 0.06);
}

.prediction-label {
    color: #62748B;
    font-size: 14px;
    font-weight: 650;
    text-transform: uppercase;
}

.prediction-value {
    color: #1769AA;
    font-size: 30px;
    font-weight: 800;
    margin-top: 5px;
}

/* Information Cards */

.info-card {
    background-color: white;
    padding: 20px;
    border-radius: 13px;
    border: 1px solid #DFE7F2;
    height: 100%;
}

.info-card h4 {
    color: #1769AA;
    margin-bottom: 8px;
}

.info-card p {
    color: #53657C;
    font-size: 14px;
}

/* Footer */

.footer {
    text-align: center;
    color: #75869B;
    font-size: 13px;
    padding-top: 20px;
}

hr {
    border-color: #DFE7F2;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🤖 HelpDesk AI</h1>
    <p>
        Intelligent support request classification.
        Automatically organize customer requests into the correct
        support department using machine learning.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATASET
# ==========================================

DATA_PATH = Path(__file__).parent / "tickets.csv"

if not DATA_PATH.exists():
    st.error(
        "We couldn't find tickets.csv. "
        "Please place it in the same folder as app.py."
    )
    st.stop()


@st.cache_data
def load_data(csv_contents):
    return pd.read_csv(StringIO(csv_contents))


try:
    csv_contents = DATA_PATH.read_text(encoding="utf-8")
    df = load_data(csv_contents)

except Exception:
    st.error(
        "There was a problem reading tickets.csv. "
        "Please make sure it is a valid CSV file."
    )
    st.stop()


# ==========================================
# VALIDATE DATASET
# ==========================================

required_columns = ["request", "category"]

expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

if not all(column in df.columns for column in required_columns):
    st.error(
        "Invalid dataset: Your CSV must contain "
        "the columns request and category."
    )
    st.stop()

if df[required_columns].isnull().any().any():
    st.error(
        "Invalid dataset: Missing values were found. "
        "Please check your CSV."
    )
    st.stop()

if (df["request"].astype(str).str.strip() == "").any():
    st.error("Invalid dataset: Some requests are blank.")
    st.stop()

if (df["category"].astype(str).str.strip() == "").any():
    st.error("Invalid dataset: Some categories are blank.")
    st.stop()

actual_counts = df["category"].value_counts().to_dict()

if len(df) != 90 or actual_counts != expected_counts:
    st.error(
        "Invalid dataset: We need exactly 90 requests, "
        "with 30 Technology, 30 Billing, and "
        "30 Account Access requests."
    )
    st.stop()


# ==========================================
# TRAIN AND EVALUATE MODEL
# ==========================================

@st.cache_resource
def train_model(csv_contents):

    data = pd.read_csv(StringIO(csv_contents))

    X = data["request"]
    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


model, accuracy, test_examples = train_model(csv_contents)


# ==========================================
# DATASET DASHBOARD
# ==========================================

st.markdown(
    '<div class="section-title">📊 Support Dataset Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Requests", len(df))
col2.metric("Technology", actual_counts["Technology"])
col3.metric("Billing", actual_counts["Billing"])
col4.metric("Account Access", actual_counts["Account Access"])


# ==========================================
# MODEL PERFORMANCE
# ==========================================

st.markdown(
    '<div class="section-title">🧠 AI Model Performance</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

col1.metric(
    "Test Accuracy",
    f"{accuracy * 100:.1f}%"
)

col2.metric(
    "Test Examples",
    test_examples
)

st.info(
    "Accuracy measures how often the model correctly classified "
    "the fictional test requests. It measures performance on "
    "fictional test data, not confidence in an individual prediction."
)


# ==========================================
# CLASSIFICATION AREA
# ==========================================

st.markdown("---")

st.markdown(
    '<div class="section-title">🔎 Classify a Support Request</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter a customer support message below. "
    "The AI will analyze the text and identify the most likely category."
)

user_request = st.text_area(
    "Customer Support Request",
    height=170,
    placeholder=(
        "Example: My computer keeps freezing whenever "
        "I open multiple applications..."
    ),
    label_visibility="visible"
)

classify_button = st.button(
    "🚀 Classify Request",
    type="primary",
    use_container_width=True
)


if classify_button:

    if not user_request.strip():

        st.warning(
            "Please enter a support request before clicking classify."
        )

    else:

        prediction = model.predict([user_request.strip()])[0]

        category_details = {
            "Technology": {
                "icon": "💻",
                "description": "This request belongs to the Technology support department."
            },
            "Billing": {
                "icon": "💳",
                "description": "This request belongs to the Billing support department."
            },
            "Account Access": {
                "icon": "🔐",
                "description": "This request belongs to the Account Access support department."
            }
        }

        details = category_details[prediction]

        st.markdown(f"""
        <div class="prediction-card">
            <div class="prediction-label">
                Predicted Support Department
            </div>
            <div class="prediction-value">
                {details["icon"]} {prediction}
            </div>
            <p style="color:#53657C; margin-top:10px;">
                {details["description"]}
            </p>
        </div>
        """, unsafe_allow_html=True)


# ==========================================
# EXAMPLE REQUESTS
# ==========================================

st.markdown("---")

st.markdown(
    '<div class="section-title">💡 Example Support Requests</div>',
    unsafe_allow_html=True
)

example1, example2, example3 = st.columns(3)

with example1:
    st.markdown("""
    <div class="info-card">
        <h4>💻 Technology</h4>
        <p>My laptop keeps freezing whenever I open multiple applications.</p>
    </div>
    """, unsafe_allow_html=True)

with example2:
    st.markdown("""
    <div class="info-card">
        <h4>💳 Billing</h4>
        <p>I was charged twice for the same subscription.</p>
    </div>
    """, unsafe_allow_html=True)

with example3:
    st.markdown("""
    <div class="info-card">
        <h4>🔐 Account Access</h4>
        <p>I forgot my password and cannot sign in.</p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# HOW IT WORKS
# ==========================================

st.markdown("---")

st.markdown(
    '<div class="section-title">⚙️ How HelpDesk AI Works</div>',
    unsafe_allow_html=True
)

step1, step2, step3 = st.columns(3)

with step1:
    st.markdown("""
    <div class="info-card">
        <h4>1. Data Collection</h4>
        <p>
            The app loads 90 fictional support requests
            from the tickets.csv dataset.
        </p>
    </div>
    """, unsafe_allow_html=True)

with step2:
    st.markdown("""
    <div class="info-card">
        <h4>2. Machine Learning</h4>
        <p>
            TF-IDF converts text into numerical features.
            Logistic Regression learns patterns from the training data.
        </p>
    </div>
    """, unsafe_allow_html=True)

with step3:
    st.markdown("""
    <div class="info-card">
        <h4>3. Classification</h4>
        <p>
            The trained model analyzes a new request
            and predicts its support category.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# DISCLAIMER AND FOOTER
# ==========================================

st.markdown("---")

st.warning(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)

st.markdown("""
<div class="footer">
    HelpDesk AI | Student Machine Learning Project
</div>
""", unsafe_allow_html=True)
