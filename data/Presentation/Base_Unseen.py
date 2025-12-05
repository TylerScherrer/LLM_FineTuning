from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer, util
from datasets import load_dataset
from tqdm import tqdm
import torch

# === Load the base Qwen model ===
model_name = "Qwen/Qwen1.5-0.5B-Chat"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
model = model.to("cuda" if torch.cuda.is_available() else "cpu")
model.eval()

# === Load the filtered evaluation dataset ===
dataset = load_dataset("json", data_files=r"C:\Users\Tyler\Downloads\final_reconstructed_textblob_test.jsonl")["train"]

dataset = dataset.shuffle(seed=42).select(range(100))  # Evaluate on 100 examples for speed

# === Load the sentence transformer model for cosine similarity
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# === Evaluation loop
similarities = []

for example in tqdm(dataset):
    text = example["text"]

    try:
        prompt = text.split("<|im_start|>assistant")[0].strip()
        target = text.split("<|im_start|>assistant\n")[-1].strip()
    except:
        continue  # skip malformed entries

    # Tokenize and generate response
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            temperature=0.7,
            top_p=0.9,
            eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>")
        )

    prediction = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    # Compute cosine similarity
    emb_pred = embedder.encode(prediction, convert_to_tensor=True)
    emb_target = embedder.encode(target, convert_to_tensor=True)
    sim_score = util.pytorch_cos_sim(emb_pred, emb_target).item()
    similarities.append(sim_score)

# === Report average similarity
avg_sim = sum(similarities) / len(similarities)
print(f"\n Base Model Semantic Similarity: {avg_sim * 100:.2f}%")
