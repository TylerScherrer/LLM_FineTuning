import torch
import warnings
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score as bert_score

warnings.filterwarnings("ignore")

# ─── CONFIG ─────────────────────────────────────
MODEL_PATH = r"C:\Users\Tyler\Downloads\qwen_full_merged\content\qwen_full_merged"
EVAL_JSONL = r"C:\Users\Tyler\PycharmProjects\CodeToDocumentation\data\matplotlib_eval.jsonl"
MAX_EXAMPLES = 100


# ─── HELPER FUNCTIONS ───────────────────────────
def zero_shot_prompt(code: str) -> str:
    return f"""<|im_start|>system
You are a senior Python engineer. Generate a thorough Google-style docstring for the following function. Output only the docstring wrapped in triple quotes.<|im_end|>
<|im_start|>user
{code}<|im_end|>
<|im_start|>assistant
"""

def generate_docstring(model, tok, code: str) -> str:
    prompt = zero_shot_prompt(code)
    inputs = tok(prompt, return_tensors="pt", truncation=True).to("cpu")
    out    = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
        eos_token_id=tok.eos_token_id,
    )
    txt = tok.decode(out[0], skip_special_tokens=True)
    if '"""' in txt:
        parts = txt.split('"""')
        if len(parts) >= 3:
            return '"""' + parts[1].strip() + '"""'
    return txt.strip()

def calculate_bleu(reference, prediction):
    smoothie = SmoothingFunction().method4
    return sentence_bleu([reference.split()], prediction.split(), smoothing_function=smoothie)

# ─── LOAD MODEL ──────────────────────────────────
print("Loading fine-tuned model onto CPU...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model     = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map="cpu",
    torch_dtype=torch.float32,
    trust_remote_code=True,
)
model.eval()

# ─── LOAD DATA ───────────────────────────────────
dataset = load_dataset("json", data_files=EVAL_JSONL, split="train")
dataset = dataset.select(range(min(MAX_EXAMPLES, len(dataset))))

# ─── RUN EVALUATION ──────────────────────────────
refs = []
hypos = []
bleu_scores = []

for i, item in enumerate(dataset):
    code = item["code"]
    reference = item["doc"].strip()
    prediction = generate_docstring(model, tokenizer, code)

    refs.append(reference)
    hypos.append(prediction)

    bleu = calculate_bleu(reference, prediction)
    bleu_scores.append(bleu)

    if i < 3:
        print(f"\n--- FINE-TUNED EXAMPLE {i+1} ---")
        print("Code:\n", code)
        print("\nReference Docstring:\n", reference)
        print("\nPredicted Docstring:\n", prediction)
        print(f"\nBLEU Score: {bleu:.4f}")

# ─── CALCULATE FINAL METRICS ─────────────────────
# Compute BERTScore ONCE for all examples
P, R, F1 = bert_score(hypos, refs, lang="en", rescale_with_baseline=True)

avg_bleu = sum(bleu_scores) / len(bleu_scores)
avg_bertscore_f1 = F1.mean().item()

print("\n" + "="*70)
print(f"Fine-tuned Model - Average BLEU: {avg_bleu:.4f}")
print(f"Fine-tuned Model - Average BERTScore F1: {avg_bertscore_f1:.4f}")
print("="*70)
