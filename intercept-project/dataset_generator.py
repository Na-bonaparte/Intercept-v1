from datasets import load_dataset
import pandas as pd

dataset = load_dataset("ag_news", split="train")

human_texts = []

for item in dataset:
    text = item["text"]
    
    if len(text) > 100:
        human_texts.append(text)

data = []

for text in human_texts[:50000]:
    data.append({
        "text": text,
        "label": 0
    })

df = pd.DataFrame(data)
df.to_csv("dataset.csv", index=False)

print("Human dataset created:", len(df))