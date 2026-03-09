import os
import joblib
import pandas as pd
import numpy as np
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from lightgbm import LGBMClassifier
from tqdm import tqdm

from features import extract_text_features
from behavior import merge_features

def load_hc3(sample_size=3000):
    print("Loading HC3 dataset...")
    try:
        # Load directly via pandas reading jsonl from huggingface
        df_raw = pd.read_json('hf://datasets/Hello-SimpleAI/HC3/all.jsonl', lines=True)
        human_texts = []
        ai_texts = []
        
        for idx, row in df_raw.iterrows():
            if isinstance(row.get('human_answers'), list):
                human_texts.extend(row['human_answers'])
            if isinstance(row.get('chatgpt_answers'), list):
                ai_texts.extend(row['chatgpt_answers'])
                
            if len(human_texts) > sample_size and len(ai_texts) > sample_size:
                break
                
        # Limit to sample_size
        human_texts = human_texts[:sample_size]
        ai_texts = ai_texts[:sample_size]
        
        df_human = pd.DataFrame({"text": human_texts, "label": 0})
        df_ai = pd.DataFrame({"text": ai_texts, "label": 1})
        df = pd.concat([df_human, df_ai], ignore_index=True)
        return df
    except Exception as e:
        print(f"Failed to load HC3: {e}")
        return pd.DataFrame()

def load_daigt(sample_size=4000):
    print("Loading DAIGT dataset (using ramensoft/daigt_v4 as mirror for DAIGT v2)...")
    try:
        ds = load_dataset("ramensoft/daigt_v4", split="train")
        df = ds.to_pandas()
        
        df = df[['text', 'label']].copy()
        
        # Ensure we have ints
        df['label'] = df['label'].astype(int)
        
        # Balance
        num_human = min(sample_size//2, len(df[df['label'] == 0]))
        num_ai = min(sample_size//2, len(df[df['label'] == 1]))
        
        df_human = df[df['label'] == 0].sample(num_human, random_state=42)
        df_ai = df[df['label'] == 1].sample(num_ai, random_state=42)
        return pd.concat([df_human, df_ai], ignore_index=True)
    except Exception as e:
        print(f"Failed to load DAIGT: {e}")
        return pd.DataFrame()

def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    print(f"Extracting features for {len(df)} rows. This might take a moment...")
    data = []
    
    # Process with progress bar
    for index, row in tqdm(df.iterrows(), total=len(df), desc="Extracting"):
        text = str(row['text'])
        label = int(row['label'])
        
        # 1. Text Features
        text_feats = extract_text_features(text)
        
        # 2. Simulated Behavior Features
        if label == 0:
            behavior = {
                "wpm": float(np.random.normal(50, 15)),
                "copy_paste_count": float(np.random.poisson(0.1)),
                "latency_ms": float(np.random.normal(2000, 500))
            }
        else:
            behavior = {
                "wpm": float(np.random.normal(120, 20)),
                "copy_paste_count": float(np.random.poisson(2)),
                "latency_ms": float(np.random.normal(500, 100))
            }
            
        behavior["wpm"] = max(0.0, behavior["wpm"])
        behavior["latency_ms"] = max(0.0, behavior["latency_ms"])
        
        merged = merge_features(text_feats, behavior)
        merged["label"] = label
        data.append(merged)
        
    return pd.DataFrame(data)

def train_and_save_model():
    df_hc3 = load_hc3()
    df_daigt = load_daigt()
    
    df_combined = pd.concat([df_hc3, df_daigt], ignore_index=True)
    
    if df_combined.empty:
        print("No data loaded. Cannot train.")
        return
        
    print(f"Total Combined Dataset Size: {len(df_combined)} rows")
    df_features = prepare_data(df_combined)
    
    X = df_features.drop(columns=["label"])
    y = df_features["label"]
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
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
    artifact = {
        "model": model,
        "feature_names": list(X.columns)
    }
    joblib.dump(artifact, "detector_model.pkl")
    print("Saved as detector_model.pkl")

if __name__ == "__main__":
    train_and_save_model()
