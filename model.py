import pandas as pd
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

print("Downloading NLTK resources...")
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

print("Loading dataset...")
df = pd.read_csv('dataset.csv')

# Preprocessing logic
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

print("Preprocessing text... (this may take a few moments)")
df['clean_text'] = df['text'].astype(str).apply(preprocess_text)

X = df['clean_text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nVectorizing text with TF-IDF...")
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("\n--- Training Naive Bayes (Main Model) ---")
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)
nb_preds = nb_model.predict(X_test_vec)
print(classification_report(y_test, nb_preds))
cm = confusion_matrix(y_test, nb_preds)
print("Confusion Matrix:\n", cm)

# Save confusion matrix as image for PPT
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=nb_model.classes_)
fig, ax = plt.subplots(figsize=(8,6))
disp.plot(cmap='Blues', ax=ax)
plt.title("Confusion Matrix - Naive Bayes")
plt.savefig("confusion_matrix.png")
print("Saved confusion_matrix.png")

print("\n--- Training Logistic Regression (Comparison) ---")
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_vec, y_train)
lr_preds = lr_model.predict(X_test_vec)
print(classification_report(y_test, lr_preds))

print("\n--- Training SVM (Bonus) ---")
svm_model = SVC(kernel='linear', probability=True)
svm_model.fit(X_train_vec, y_train)
svm_preds = svm_model.predict(X_test_vec)
print(classification_report(y_test, svm_preds))

# Bonus Move: Save the model
best_model = nb_model # Keeping Naive Bayes as Main model as originally targeted
print("\n[BEST] Selected Main Model: Naive Bayes")

print("Saving model and vectorizer...")
with open("model.pkl", "wb") as f:
    pickle.dump(best_model, f)
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
print("Saved model.pkl and vectorizer.pkl successfully!")
