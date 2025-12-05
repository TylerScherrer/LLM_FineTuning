import json
from datasets import Dataset

# Load your current role/content chat file
lines = []
with open("../data/fine_tune_ready.jsonl", "r") as f:
    for line in f:
        lines.append(json.loads(line.strip()))

# Combine user/assistant pairs into one prompt/completion example
pairs = []
current_prompt = None

for item in lines:
    if item["role"] == "user":
        current_prompt = item["content"]
    elif item["role"] == "assistant" and current_prompt:
        pairs.append({
            "prompt": current_prompt.strip(),
            "completion": item["content"].strip()
        })
        current_prompt = None

# Create HuggingFace-compatible dataset
dataset = Dataset.from_list(pairs)

# Optional: Save it for debugging
dataset.to_json("fine_tune_pairs.jsonl", lines=True)

print("✅ Rebuilt dataset. First example:", dataset[0])
