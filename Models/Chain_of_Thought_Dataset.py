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
    "You are a senior Python developer. Before writing a docstring, explain how the function works step-by-step. "
    "Then generate a thorough Google-style docstring including:\n"
    "- Summary\n- Args with types and descriptions\n- Returns\n- Raises\n- Example\n"
    "Only include the final docstring wrapped in triple quotes.\n"
    "<|im_end|>\n"
)

few_shot_examples = [
    {
        "input": "def greet(name):\n    return f\"Hello {name}\"",
        "output": '''"""
Summary:
    Return a personalized greeting message.

Args:
    name (str): The name of the person to greet.

Returns:
    str: A greeting string formatted with the provided name.

Raises:
    None

Example:
    >>> greet(\"Alice\")
    'Hello Alice'
"""'''
    },
    {
        "input": "def add(a, b):\n    return a + b",
        "output": '''"""
Summary:
    Compute the sum of two numbers.

Args:
    a (int or float): The first addend.
    b (int or float): The second addend.

Returns:
    int or float: The sum of `a` and `b`.

Raises:
    None

Example:
    >>> add(2, 3)
    5
"""'''
    }
]

# === File paths ===
input_path = Path(r"C:\Users\Tyler\OneDrive\Desktop\Full_Dataset_ChatFormatted.jsonl")
output_path = Path("chain_of_thought_dataset.jsonl")
error_path = Path("chain_of_thought_errors.jsonl")

# === Prompt builder ===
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
    prompt += "<|im_start|>user\n" + code + "\n<|im_end|>\n<|im_start|>assistant\n"
    return prompt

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

# === Save good ===
def save_example(code: str, docstring: str):
    entry = {
        "code": code,
        "variants": {
            "chain_of_thought": docstring
        }
    }
    with output_path.open("a", encoding="utf-8") as f:
        json.dump(entry, f)
        f.write("\n")

# === Save errors ===
def save_error(code: str, error_msg: str):
    entry = {
        "code": code,
        "error": error_msg
    }
    with error_path.open("a", encoding="utf-8") as f:
        json.dump(entry, f)
        f.write("\n")

# === Filter ===
def is_eligible(code: str) -> bool:
    return not (
        "@pytest" in code
        or code.strip().startswith("def test_")
        or "@fixture" in code
        or code.strip().startswith("@fixture")
        or "__test__" in code
        or code.strip().lower().startswith("test")
    )

# === Run dataset ===
def run_on_dataset(max_examples=None, preview_count=5, sleep_between=0.5):
    print("\U0001F4C1 Loading from:", input_path)
    print("\U0001F4BE Saving to:", output_path)
    print("\U0001F9F9 Logging errors to:", error_path)

    with input_path.open("r", encoding="utf-8") as infile:
        lines = infile.readlines()

    random.shuffle(lines)
   # output_path.write_text("")  # Clear old results
   # error_path.write_text("")   # Clear old errors

    processed = 0

    for idx, line in enumerate(lines):
        if max_examples and processed >= max_examples:
            break

        try:
            sample = json.loads(line)
            code = sample["messages"][1]["content"]

            if not is_eligible(code):
                continue

            snippet = code.strip().splitlines()[0][:80]
            print(f"\n\U0001F9E0 Processing #{processed}: {snippet}")

            doc = generate_docstring(code)

            if not (doc.startswith('"""') and doc.endswith('"""')):
                raise ValueError("Output is not a valid docstring format.")

            print("✅ Docstring OK.")
            save_example(code, doc)

            if processed < preview_count:
                print("\U0001F4DD Preview:\n", doc)

            time.sleep(sleep_between)
            processed += 1

        except Exception as e:
            print(f"❌ Error at #{idx}: {e}")
            save_error(code, str(e))

# === Entry point ===
if __name__ == "__main__":
    run_on_dataset(max_examples=20000, preview_count=5, sleep_between=0.5)
