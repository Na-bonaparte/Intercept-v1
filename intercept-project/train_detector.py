import pandas as pd
from xgboost import XGBClassifier
from feature_extractor import extract_features

data = pd.read_csv("dataset.csv")

X = []
y = []

for _, row in data.iterrows():

    features = extract_features(row["text"])

    X.append(features)
    y.append(row["label"])

model = XGBClassifier()

model.fit(X, y)

print("Model trained")