import pandas as pd

human = pd.read_csv("human_samples.csv")
ai = pd.read_csv("ai_samples.csv")

dataset = pd.concat([human, ai])

dataset = dataset.sample(frac=1)

dataset.to_csv("dataset.csv", index=False)

print("Final dataset size:", len(dataset))