from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, PeftConfig
from sentence_transformers import SentenceTransformer, util
import torch

# Load dataset
dataset = load_dataset("json", data_files=r"C:\Users\Tyler\OneDrive\Desktop\final_messages_with_tokens.jsonl")["train"]

# Adapter path
adapter_path = r"C:\Users\Tyler\Downloads\qwen\qwen-finetuned\checkpoint-4600"
config = PeftConfig.from_pretrained(adapter_path)
base_model = AutoModelForCausalLM.from_pretrained(config.base_model_name_or_path)
tokenizer = AutoTokenizer.from_pretrained(config.base_model_name_or_path)

# Load and prepare model
model = PeftModel.from_pretrained(base_model, adapter_path)
model = model.merge_and_unload().to("cuda" if torch.cuda.is_available() else "cpu")
model.eval()

# Load semantic similarity model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

references = []
hypotheses = []
similarities = []

# Evaluate on first 100 examples
for example in tqdm(dataset.select(range(100))):
    prompt = example["messages"][1]["content"]
    target = example["messages"][2]["content"]

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=100)
    prediction = tokenizer.decode(output[0], skip_special_tokens=True)

    references.append([target.strip().split()])
    hypotheses.append(prediction.strip().split())

    # Semantic similarity
    emb_pred = embedder.encode(prediction, convert_to_tensor=True)
    emb_target = embedder.encode(target, convert_to_tensor=True)
    sim_score = util.pytorch_cos_sim(emb_pred, emb_target).item()
    similarities.append(sim_score)

# Calculate BLEU score
bleu_score = corpus_bleu(references, hypotheses, smoothing_function=SmoothingFunction().method1)

# Calculate average semantic similarity
semantic_similarity = sum(similarities) / len(similarities)

# Output
print(f"\nBLEU Score: {bleu_score * 100:.2f}")
print(f"Avg Semantic Similarity: {semantic_similarity * 100:.2f}")
