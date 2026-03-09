import joblib
import pandas as pd
from typing import Dict, Any

from features import extract_text_features

class AIDetector:
    def __init__(self, model_path: str = "detector_model.pkl"):
        try:
            artifact = joblib.load(model_path)
            self.model = artifact["model"]
            self.feature_names = artifact["feature_names"]
        except FileNotFoundError:
            raise RuntimeError(f"Model file {model_path} not found. Run train_model.py first.")
            
    def predict(self, text: str) -> Dict[str, Any]:
        """
        Predict if the given text answer is AI-generated based on the text.
        Returns a dictionary with the prediction and confidence probability.
        """
        text_feats = extract_text_features(text)
        
        # Ensure identical feature order as training
        df = pd.DataFrame([text_feats])
        # Add any missing features with 0.0 just in case
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0.0
                
        # Reorder to match training
        df = df[self.feature_names]
        
        prob_ai = self.model.predict_proba(df)[0][1]
        is_ai = bool(prob_ai > 0.5)
        
        return {
            "is_ai_generated": is_ai,
            "ai_probability": float(prob_ai),
            "features_used": text_feats
        }

def manual_test():
    print("Loading AI Detector...")
    detector = AIDetector()
    
    print("\n--- Manual Verification Utility ---")
    while True:
        print("\nScenario: Interview candidate is answering.")
        text = input("Enter candidate answer text (or 'q' to quit): ")
        if text.lower() == 'q':
            break
        result = detector.predict(text)
        print("\n--- Detection Result ---")
        print(f"Is AI Generated: {result['is_ai_generated']} (Probability: {result['ai_probability']:.1%})")

if __name__ == "__main__":
    manual_test()
