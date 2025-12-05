from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, PeftConfig
from sentence_transformers import SentenceTransformer, util
import torch

# === Load dataset
dataset = load_dataset("json", data_files=r"C:\Users\Tyler\Downloads\final_reconstructed_textblob_test.jsonl")["train"]
dataset = dataset.shuffle(seed=42).select(range(100))

# === Load PEFT model
adapter_path = r"C:\Users\Tyler\Downloads\Thursdays_Model"
config = PeftConfig.from_pretrained(adapter_path)
base_model = AutoModelForCausalLM.from_pretrained(config.base_model_name_or_path)
tokenizer = AutoTokenizer.from_pretrained(config.base_model_name_or_path)

model = PeftModel.from_pretrained(base_model, adapter_path)
model = model.merge_and_unload().to("cuda" if torch.cuda.is_available() else "cpu")
model.eval()

# === Sentence transformer
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# === Evaluation
references, hypotheses, similarities = [], [], []

for example in tqdm(dataset):
    full_text = example["text"]

    try:
        prompt = full_text.split("<|im_start|>assistant")[0].strip()
        target = full_text.split("<|im_start|>assistant\n")[-1].strip()
    except:
        continue  # Skip malformed lines

    # Generate
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            temperature=0.7,
            top_p=0.9,
            eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>")
        )

    prediction = tokenizer.decode(output[0], skip_special_tokens=True)

    # BLEU
    references.append([target.strip().split()])
    hypotheses.append(prediction.strip().split())

    # Semantic similarity
    emb_pred = embedder.encode(prediction.strip(), convert_to_tensor=True)
    emb_target = embedder.encode(target.strip(), convert_to_tensor=True)
    sim_score = util.pytorch_cos_sim(emb_pred, emb_target).item()
    similarities.append(sim_score)

# === Final scores
bleu_score = corpus_bleu(references, hypotheses, smoothing_function=SmoothingFunction().method1)
avg_similarity = sum(similarities) / len(similarities)

print(f"\nBLEU Score: {bleu_score * 100:.2f}")
print(f"Avg Semantic Similarity: {avg_similarity * 100:.2f}")
