import subprocess
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

topics = [
"technology",
"economics",
"history",
"space exploration",
"machine learning",
"climate change",
"psychology",
"education",
"healthcare",
"biology"
]

def generate_sample(topic):

    prompt = f"Write a 150 word paragraph about {topic}"

    result = subprocess.run(
        ["ollama", "run", "llama3", prompt],
        capture_output=True,
        text=True
    )

    return {
        "text": result.stdout.strip(),
        "label": 1
    }

tasks = []

for i in range(50000):
    topic = topics[i % len(topics)]
    tasks.append(topic)

samples = []

with ThreadPoolExecutor(max_workers=6) as executor:
    for result in executor.map(generate_sample, tasks):
        samples.append(result)

ai_df = pd.DataFrame(samples)
ai_df.to_csv("ai_samples.csv", index=False)

print("AI samples generated:", len(ai_df))