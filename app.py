import streamlit as st
import pickle
import matplotlib.pyplot as plt
import nltk
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from collections import Counter
import re

# Preprocessing setup
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
except Exception:
    pass

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

# Keyword highlighting for "cool" UI effect
def highlight_keywords(text):
    keywords = ['sad', 'tired', 'stressed', 'hopeless', 'depressed', 'anxious', 'alone', 'cry', 'pain', 'overwhelmed']
    highlighted = text
    for kw in keywords:
        highlighted = re.sub(rf'\b({kw})\b', r'<b style="color:#ef4444;">\1</b>', highlighted, flags=re.IGNORECASE)
    return highlighted

@st.cache_resource
def load_models():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_models()

st.set_page_config(page_title="MH Detection", page_icon="🧠", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0f172a;
        color: white;
    }
    h1, h2, h3, p, span, label, div {
        color: #e2e8f0;
    }
    .stTextArea textarea {
        background-color: #1e293b !important;
        color: white !important;
        border: 1px solid #334155;
    }
    .stButton>button {
        background-color: #3b82f6;
        color: white;
        border-radius: 8px;
        border: None;
        padding: 10px 24px;
        transition: 0.3s;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #2563eb;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🧠 AI-Powered Mental Health Detection")

st.sidebar.title("About Project")
st.sidebar.info("AI-based Mental Health Detection using NLP & ML.\n\nModels Built: Naive Bayes, Logistic Regression, SVM.")
st.sidebar.markdown("---")
st.sidebar.markdown("👨‍💻 **Made by:** Shubh Sharma")
st.sidebar.markdown("📚 **Course:** DWDM Project")

st.write("Enter your thoughts and analyze your mental state using AI.")

# Mode switch
mode = st.radio("Select Analysis Mode", ["Single Message", "Multiple Messages (Social Media Mode)"], horizontal=True)

if "history" not in st.session_state:
    st.session_state.history = []

# Dynamic input box text
prompt_text = "Type what's on your mind..." if "Single" in mode else "Draft your posts here...\n(Separate posts by hitting Enter on a new line)"
user_input = st.text_area("🧠 Enter your thoughts:", height=150, placeholder=prompt_text)

if st.button("Analyze ✨"):
    if user_input.strip() == "":
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Analyzing your mental state..."):
            
            # Multi-message split logic
            if "Multiple" in mode:
                messages = [m.strip() for m in user_input.split('\n') if m.strip()]
            else:
                messages = [user_input.strip()]
                
            if not messages:
                 st.warning("Please enter valid text.")
                 st.stop()
                 
            # Vectorize all messages
            cleaned_msgs = [preprocess_text(msg) for msg in messages]
            vec_in = vectorizer.transform(cleaned_msgs)
            
            # Predict all
            preds = model.predict(vec_in)
            probs = model.predict_proba(vec_in)
            classes = model.classes_
            
            # Aggregate for Overall
            if len(messages) == 1:
                overall_result = preds[0]
                overall_prob = probs[0]
            else:
                counts = Counter(preds)
                overall_result = counts.most_common(1)[0][0]
                overall_prob = probs.mean(axis=0) # average probabilities
            
            # Calculate Risk Level
            if overall_result == "Depressed":
                risk = "High Risk"
                status_color = "🔴"
            elif overall_result == "Stressed":
                risk = "Medium Risk"
                status_color = "⚠️"
            else:
                risk = "Low Risk"
                status_color = "🟢"
                
            st.session_state.history.append((user_input, overall_result, risk))
            confidence = max(overall_prob) * 100
            
            st.markdown("---")
            st.subheader("🔍 Analysis Results")
            
            col1, col2 = st.columns([1, 1])
            with col1:
                st.markdown(f"### {status_color} Status: {overall_result}")
                
                # Risk level badge matching color
                if "High" in risk:
                    st.error(f"**Risk Level:** {risk} 🚨")
                    st.error("Consider talking to someone you trust or seeking professional help.")
                elif "Medium" in risk:
                    st.warning(f"**Risk Level:** {risk} ⚠️")
                    st.warning("Try relaxation techniques like taking a walk or doing breathing exercises.")
                else:
                    st.success(f"**Risk Level:** {risk} 🟢")
                    st.success("You seem to be doing well! Keep up the good work.")
                
                # Confidence Progress bar
                st.write(f"**Confidence Score:** {confidence:.1f}%")
                st.progress(int(confidence))
                
                # Keyword Highlights Show
                st.markdown("##### AI Text Understanding:")
                for msg in messages:
                    st.markdown(f"> \"{highlight_keywords(msg)}\"", unsafe_allow_html=True)
                
            with col2:
                st.markdown("### Prediction Distribution")
                fig, ax = plt.subplots()
                fig.patch.set_facecolor('#0f172a')
                # Try to map colors: Assuming classes are alphabetical ['Depressed', 'Normal', 'Stressed']
                default_colors = ['#ef4444', '#22c55e', '#f59e0b']
                ax.pie(overall_prob, labels=classes, autopct='%1.1f%%', textprops={'color':"w"}, colors=default_colors)
                st.pyplot(fig)


if st.session_state.history:
    st.markdown("---")
    st.subheader("📜 Recent History")
    for txt, res, risk in reversed(st.session_state.history[-5:]):
        color = "🟢" if res=="Normal" else "⚠️" if res=="Stressed" else "🔴"
        st.write(f"- {color} **{res}** | {risk}: {txt[:50]}...")

st.markdown("---")
st.subheader("📊 Model Performance (Accuracy)")
models = ["Naive Bayes", "Logistic Regression", "SVM"]
accuracy = [0.87, 0.92, 0.93]

fig_acc, ax_acc = plt.subplots(figsize=(6, 3))
fig_acc.patch.set_facecolor('#0f172a')
ax_acc.set_facecolor('#0f172a')
ax_acc.bar(models, accuracy, color=['#3b82f6', '#10b981', '#f59e0b'])
ax_acc.set_title("Model Comparison", color='white')
ax_acc.set_ylabel("Accuracy", color='white')
ax_acc.tick_params(colors='white')
for spine in ax_acc.spines.values():
    spine.set_color('white')
st.pyplot(fig_acc)

st.markdown("---")
st.caption("🚀 Powered by Machine Learning + NLP Pipeline")
st.caption("👨‍💻 **Made by Shubh Sharma | DWDM Project**")
st.caption("⚠️ This is an AI-based prediction tool and not a medical diagnosis.")
