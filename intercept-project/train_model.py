import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from lightgbm import LGBMClassifier

from features import extract_text_features
from behavior import merge_features

def simulate_training_data(num_samples: int = 1000) -> pd.DataFrame:
    """
    Simulate a dummy dataset of human vs AI text and behavior for initial training.
    In a real scenario, this would load a CSV or connect to a database.
    Label 0 = Human, Label 1 = AI
    """
    data = []
    
    # Text templates for simulation
    human_texts = [
        "I think my greatest strength is my problem-solving ability.",
        "To be honest, I struggled with the frontend part but got it working eventually.",
        "Well, I usually use React, but I'm open to learning Angular if needed.",
        "Uh, basically I just wrote a script to automate the deployment process.",
        "Let me think... yes, we used PostgreSQL for that project."
    ]
    
    ai_texts = [
        "My greatest strength lies in my proven ability to analyze complex problems and deliver scalable solutions efficiently.",
        "In overcoming challenges, I utilize a systematic approach to debugging, ensuring robust and maintainable code architecture.",
        "I am highly proficient in React and continually expand my technical repertoire to include emergent frameworks.",
        "The automated deployment pipeline was orchestrated leveraging CI/CD principles to optimize delivery cadences.",
        "Furthermore, the relational database management system implemented was PostgreSQL, selected for its ACID compliance."
    ]

    for i in range(num_samples):
        # 0 for human, 1 for AI
        label = np.random.choice([0, 1])
        
        if label == 0:
            text = np.random.choice(human_texts)
            # Humans type slower, paste less, have varied latency
            behavior = {
                "wpm": np.random.normal(50, 15),
                "copy_paste_count": np.random.poisson(0.1),
                "latency_ms": np.random.normal(2000, 500)
            }
        else:
            text = np.random.choice(ai_texts)
            # AI responses might be pasted quickly or typed implausibly fast
            # We assume the user translates LLM output into the interview
            behavior = {
                "wpm": np.random.normal(120, 20),
                "copy_paste_count": np.random.poisson(2),
                "latency_ms": np.random.normal(500, 100)
            }
            
        # Ensure non-negative
        behavior["wpm"] = max(0, behavior["wpm"])
        behavior["latency_ms"] = max(0, behavior["latency_ms"])
        
        # Extract features
        text_feats = extract_text_features(text)
        merged = merge_features(text_feats, behavior)
        
        row = merged
        row["label"] = label
        data.append(row)
        
    return pd.DataFrame(data)

def train_and_save_model():
    print("Generating simulated dataset...")
    df = simulate_training_data(1000)
    
    X = df.drop(columns=["label"])
    y = df["label"]
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training LightGBM model...")
    model = LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    
    print("Saving model artifact...")
    # Save the model and the feature names to ensure inputs match correctly during inference
    artifact = {
        "model": model,
        "feature_names": list(X.columns)
    }
    joblib.dump(artifact, "detector_model.pkl")
    print("Saved as detector_model.pkl")

if __name__ == "__main__":
    train_and_save_model()
