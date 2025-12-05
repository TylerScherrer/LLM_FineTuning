import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path

# --- Load model ---
model_path = r"C:\Users\Tyler\Downloads\qwen_full_merged\content\qwen_full_merged"
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float32,
    device_map="cpu",
    trust_remote_code=True,
)
model.eval()

# --- Few-shot prompt config ---
SYSTEM_PROMPT = (
    "<|im_start|>system\n"
    "You are a helpful assistant that writes accurate Python docstrings for functions.\n"
    "<|im_end|>\n\n"
)

few_shot_examples = [
    {
        "input": "def greet(name):\n    return f\"Hello {name}\"",
        "output": '''"""Return a personalized greeting message."""'''
    },
    {
        "input": "def add(a, b):\n    return a + b",
        "output": '''"""Add two numbers and return the result."""'''
    }
]

# --- Paths ---
input_path = Path(r"C:\Users\Tyler\OneDrive\Desktop\Full_Dataset_ChatFormatted.jsonl")
output_path = Path("few_shot_dataset.jsonl")

# --- Prompt builder ---
def build_prompt(code: str) -> str:
    prompt = SYSTEM_PROMPT
    for ex in few_shot_examples:
        prompt += (
            "<|im_start|>user\n"
            f"{ex['input']}\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            f"{ex['output']}\n"
            "<|im_end|>\n\n"
        )
    prompt += (
        "<|im_start|>user\n"
        f"{code}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return prompt

# --- Docstring extractor ---
def extract_docstring(text: str) -> str:
    if '"""' not in text:
        raise RuntimeError("No triple-quoted docstring found.")
    parts = text.split('"""')
    if len(parts) < 3:
        raise RuntimeError("Unexpected docstring format.")
    return '"""' + parts[-2].strip() + '"""'

# --- Generation ---
def generate_docstring(code: str) -> str:
    prompt = build_prompt(code)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False,
        temperature=0.2,
        eos_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return extract_docstring(decoded)

# --- Save result ---
def save_example(code: str, docstring: str):
    entry = {
        "code": code,
        "variants": {
            "few_shot": docstring
        }
    }
    with output_path.open("a", encoding="utf-8") as f:
        json.dump(entry, f)
        f.write("\n")

# --- Run on input dataset ---
def run_on_dataset(max_examples=None):
    print("📁 Loading from:", input_path)
    print("💾 Saving to:", output_path)

    output_path.write_text("")  # Clear output file

    with input_path.open("r", encoding="utf-8") as infile:
        for idx, line in enumerate(infile):
            if max_examples is not None and idx >= max_examples:
                break

            try:
                sample = json.loads(line)
                code = sample["messages"][1]["content"]

                print(f"\n🧪 Processing function #{idx}")
                doc = generate_docstring(code)
                print("✅ Generated docstring.")
                save_example(code, doc)
                print("💾 Saved to dataset.")

            except Exception as e:
                print(f"❌ Error at index {idx}: {e}")

if __name__ == "__main__":
    run_on_dataset()
