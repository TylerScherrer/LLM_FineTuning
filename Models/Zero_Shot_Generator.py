import json
import torch
import random
import time
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path

# === Load model ===
model_path = r"C:\Users\Tyler\Downloads\qwen_full_merged\content\qwen_full_merged"
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float32,
    device_map="cpu",
    trust_remote_code=True,
)
model.eval()

# === Prompt configuration ===
SYSTEM_PROMPT = (
    "<|im_start|>system\n"
    "You are a senior Python developer. Write a complete and accurate Google-style Python docstring "
    "for the given function. Include:\n"
    "- Summary of what the function does\n"
    "- Args with types and clear descriptions\n"
    "- Returns with type and explanation\n"
    "- Raises if any\n"
    "- Example usage if meaningful\n"
    "Only return the final docstring wrapped in triple quotes.\n"
    "<|im_end|>\n"
)

# === File paths ===
input_path = Path(r"C:\Users\Tyler\OneDrive\Desktop\Full_Dataset_ChatFormatted.jsonl")
output_path = Path("zeroshot_dataset.jsonl")
error_path = Path("zeroshot_errors.jsonl")

# === Prompt builder ===
def build_prompt(code: str) -> str:
    return f"{SYSTEM_PROMPT}<|im_start|>user\n{code}\n<|im_end|>\n<|im_start|>assistant\n"

# === Extractor ===
def extract_docstring(text: str) -> str:
    if '"""' not in text:
        raise RuntimeError("Missing triple quotes in output.")
    parts = text.split('"""')
    if len(parts) < 3:
        raise RuntimeError("Malformed triple-quoted block.")
    return '"""' + parts[-2].strip() + '"""'

# === Inference ===
def generate_docstring(code: str) -> str:
    prompt = build_prompt(code)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False,
        temperature=0.2,
        eos_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return extract_docstring(decoded)

# === Save valid output ===
def save_example(code: str, docstring: str):
    entry = {
        "code": code,
        "variants": {
            "zero_shot": docstring
        }
    }
    with output_path.open("a", encoding="utf-8") as f:
        json.dump(entry, f)
        f.write("\n")

# === Save error ===
def save_error(code: str, error_msg: str):
    entry = {
        "code": code,
        "error": error_msg
    }
    with error_path.open("a", encoding="utf-8") as f:
        json.dump(entry, f)
        f.write("\n")

# === Filter function definitions only ===
def is_eligible(code: str) -> bool:
    return not (
        "@pytest" in code
        or code.strip().startswith("def test_")
        or "@fixture" in code
        or code.strip().startswith("@fixture")
        or "__test__" in code
        or code.strip().lower().startswith("test")
    )

# === Main loop ===
def run_on_dataset(max_examples=None, preview_count=5, sleep_between=0.5):
    print("Loading from:", input_path)
    print("Saving to:", output_path)
    print("Logging errors to:", error_path)

    with input_path.open("r", encoding="utf-8") as infile:
        lines = infile.readlines()

    random.shuffle(lines)
    processed = 0

    for idx, line in enumerate(lines):
        if max_examples and processed >= max_examples:
            break

        try:
            sample = json.loads(line)
            code = sample["messages"][1]["content"]

            if not is_eligible(code):
                continue

            print(f"\nProcessing #{processed}: {code.strip().splitlines()[0][:80]}")

            doc = generate_docstring(code)

            if not (doc.startswith('"""') and doc.endswith('"""')):
                raise ValueError("Output is not a valid docstring format.")

            print("Docstring generated successfully.")
            save_example(code, doc)

            if processed < preview_count:
                print("Preview:\n", doc)

            time.sleep(sleep_between)
            processed += 1

        except Exception as e:
            print(f"Error at #{idx}: {e}")
            save_error(code, str(e))

# === Entry point ===
if __name__ == "__main__":
    run_on_dataset(max_examples=20000, preview_count=5, sleep_between=0.5)
