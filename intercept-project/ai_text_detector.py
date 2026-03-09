# ai_text_detector.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
import joblib

# -------------------------------
# 1️⃣ Load Dataset
# -------------------------------
data = pd.read_csv("dataset.csv")  # your dataset with columns: text,label
print("Dataset loaded. Total samples:", len(data))

# -------------------------------
# 2️⃣ Feature Extraction Function
# -------------------------------
def extract_features(text):
    words = text.split()
    avg_word_length = np.mean([len(w) for w in words]) if words else 0
    sentence_count = text.count('.') + text.count('!') + text.count('?')
    
    punctuation_count = sum([1 for c in text if c in ".,;:!?"])
    capital_words = sum([1 for w in words if w.isupper()])
    
    return [
        len(text),            # total characters
        len(words),           # total words
        avg_word_length,      # avg word length
        sentence_count,       # number of sentences
        punctuation_count,    # punctuation density
        capital_words         # capitalization usage
    ]

# -------------------------------
# 3️⃣ Convert Text to Features
# -------------------------------
X = np.array([extract_features(t) for t in data['text']])
y = data['label'].values

print("Feature matrix shape:", X.shape)
print("Labels shape:", y.shape)

# -------------------------------
# 4️⃣ Split Train/Test
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Training samples:", len(X_train), "Test samples:", len(X_test))

# -------------------------------
# 5️⃣ Train XGBoost Classifier
# -------------------------------
model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    use_label_encoder=False,
    eval_metric='logloss'
)

print("Training model...")
model.fit(X_train, y_train)
print("Training complete!")

# -------------------------------
# 6️⃣ Evaluate Model
# -------------------------------
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# -------------------------------
# 7️⃣ Save Model
# -------------------------------
joblib.dump(model, 'ai_text_detector.pkl')
print("Model saved as 'ai_text_detector.pkl'")

# -------------------------------
# 8️⃣ Test Prediction Function
# -------------------------------
def test_text(sample_text):
    features = np.array([extract_features(sample_text)])
    prediction = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1]  # probability AI
    print("Sample text prediction:", "AI" if prediction == 1 else "Human")
    print("AI probability:", round(prob*100, 2), "%")

# Example test
if __name__ == "__main__":
    sample = "This is an AI-generated paragraph about machine learning techniques."
    test_text(sample)