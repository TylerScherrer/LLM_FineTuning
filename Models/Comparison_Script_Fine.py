import json
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from bert_score import score as bert_score

# Fine-tuned model path
MODEL_PATH = r"C:\Users\Tyler\Downloads\qwen_full_merged\content\qwen_full_merged"

# Load fine-tuned model
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32,
    device_map="cpu",
    trust_remote_code=True,
)

model.eval()

def zero_shot_prompt(code):
    return f"""<|im_start|>system
You are a helpful assistant that writes Python docstrings.<|im_end|>
<|im_start|>user
{code}<|im_end|>
<|im_start|>assistant
"""

def get_generated_docstring(prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
        temperature=0.2,
        eos_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if '"""' in decoded:
        parts = decoded.split('"""')
        if len(parts) >= 3:
            return '"""' + parts[1].strip() + '"""'
    return decoded.strip()

def calculate_bleu(reference, prediction):
    smoothie = SmoothingFunction().method4
    reference_tokens = reference.split()
    prediction_tokens = prediction.split()
    return sentence_bleu([reference_tokens], prediction_tokens, smoothing_function=smoothie)

def calculate_bertscore(reference, prediction):
    P, R, F1 = bert_score([prediction], [reference], lang="en", rescale_with_baseline=True)
    return P[0].item(), R[0].item(), F1[0].item()

def process_three_functions():
    dataset = load_dataset("json", data_files="../data/dataset.jsonl", split="train")
    for i in range(3):
        item = dataset[i]
        code = item["code"]
        expected = item["doc"]

        print("\n=================== FINE-TUNED MODEL FUNCTION {} ===================\n".format(i + 1))
        print("- Function Code:\n")
        print(code)
        print("\nExpected Docstring:\n")
        print(expected)

        prompt = zero_shot_prompt(code)
        result = get_generated_docstring(prompt)

        print("\nPredicted Docstring:\n")
        print(result)

        bleu = calculate_bleu(expected, result)
        print("\nBLEU Score: {:.4f}".format(bleu))

        P, R, F1 = calculate_bertscore(expected, result)
        print("BERTScore Precision: {:.4f}".format(P))
        print("BERTScore Recall: {:.4f}".format(R))
        print("BERTScore F1: {:.4f}".format(F1))

        print("\n" + "=" * 70)

if __name__ == "__main__":
    process_three_functions()
