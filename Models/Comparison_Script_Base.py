import torch
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score as bert_score

# ─── USER CONFIG ───────────────────────────────
BASE_NAME    = "Qwen/Qwen1.5-0.5B-Chat"
EVAL_JSONL   = r"C:\Users\Tyler\PycharmProjects\CodeToDocumentation\data\matplotlib_eval.jsonl"
MAX_EXAMPLES = 100

# ─── HELPERS ────────────────────────────────────
def zero_shot_prompt(code: str) -> str:
    return f"""<|im_start|>system
You are a helpful assistant that writes Python docstrings.<|im_end|>
<|im_start|>user
Generate a Python docstring for the following function:

{code}

Only respond with the docstring.<|im_end|>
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
    reference_tokens = reference.split()
    prediction_tokens = prediction.split()
    return sentence_bleu([reference_tokens], prediction_tokens, smoothing_function=smoothie)

def calculate_bertscore(reference, prediction):
    P, R, F1 = bert_score([prediction], [reference], lang="en", rescale_with_baseline=True)
    return P[0].item(), R[0].item(), F1[0].item()

# ─── LOAD DATA ───────────────────────────────────
ds = load_dataset("json", data_files=EVAL_JSONL, split="train")
if len(ds) > MAX_EXAMPLES:
    ds = ds.select(range(MAX_EXAMPLES))

# ─── LOAD BASE MODEL ─────────────────────────────
print("Loading base Qwen1.5 model onto CPU…")
tokenizer = AutoTokenizer.from_pretrained(BASE_NAME, trust_remote_code=True)
model     = AutoModelForCausalLM.from_pretrained(
    BASE_NAME,
    device_map="cpu",
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
)
model.eval()

# ─── RUN EVALUATION ──────────────────────────────
bleu_scores = []
bertscore_f1s = []

for i, ex in enumerate(ds):
    code = ex["code"]
    reference = ex["doc"].strip()
    prediction = generate_docstring(model, tokenizer, code)

    bleu = calculate_bleu(reference, prediction)
    bleu_scores.append(bleu)

    _, _, f1 = calculate_bertscore(reference, prediction)
    bertscore_f1s.append(f1)

    if i < 3:
        print(f"\n--- EXAMPLE {i+1} ---")
        print("Code:\n", code)
        print("\nReference Docstring:\n", reference)
        print("\nPredicted Docstring:\n", prediction)
        print(f"\nBLEU Score: {bleu:.4f}")
        print(f"BERTScore F1: {f1:.4f}")

# ─── PRINT FINAL AVERAGES ─────────────────────────
avg_bleu = sum(bleu_scores) / len(bleu_scores)
avg_bertscore_f1 = sum(bertscore_f1s) / len(bertscore_f1s)

print("\n" + "="*70)
print(f"Base Qwen1.5 - Average BLEU Score: {avg_bleu:.4f}")
print(f"Base Qwen1.5 - Average BERTScore F1: {avg_bertscore_f1:.4f}")
print("="*70)
