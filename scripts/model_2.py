import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Path to your merged model
model_path = r"C:\Users\Tyler\Downloads\final_merged_model\final_merged_model"

# Load model + tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)

# Hardcoded path to your dataset
jsonl_path = "../data/dataset.jsonl"

# Few-shot examples
few_shot_examples = [
    {
        "input": "def greet(name):\n    return f\"Hello {name}\"",
        "output": "\"\"\"Return a greeting message using the user's name.\"\"\""
    },
    {
        "input": "def add(a, b):\n    return a + b",
        "output": "\"\"\"Add two numbers and return the result.\"\"\""
    }
]

# Prompt templates
def zero_shot_prompt(code):
    return f"Generate a Python docstring for the following function:\n\n{code}\n\nOnly respond with the docstring."

def few_shot_prompt(code):
    prompt = "Here are some examples:\n"
    for ex in few_shot_examples:
        prompt += f"Function:\n{ex['input']}\nDocstring:\n{ex['output']}\n\n"
    prompt += f"Function:\n{code}\nDocstring:"
    return prompt

def chain_of_thought_prompt(code):
    return f"""You are a Python developer. Think step-by-step and generate a docstring for the function below.

Function:
{code}

Respond only with the docstring in triple quotes.
"""

def structured_prompt(code):
    return f"""You are a senior Python developer writing professional documentation.

Please write a complete Google-style docstring for the following function. Include summary, arguments, and return type if applicable.

Function:
{code}
"""

# ⭐ NEW: Instead of ollama.generate, use Huggingface generation
def get_generated_docstring(prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,  # Or smaller like 128
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,  # ✅ STOP after model hits EOS
    )
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    result = decoded[len(prompt):].strip()

    # ✅ Clean up weird repetitions by taking first triple-quote block only
    if '"""' in result:
        parts = result.split('"""')
        if len(parts) >= 3:
            return '"""' + parts[1].strip() + '"""'

    return result


# Run all prompts on the first 2 dataset entries
def process_two_functions():
    with open(jsonl_path, "r", encoding="utf-8") as file:
        for i, line in enumerate(file):
            if i >= 2:
                break
            item = json.loads(line)
            code = item["code"]
            expected = item["doc"]

            print(f"\n============================== FUNCTION {i + 1} ==============================\n")
            print("🔹 Function Code:\n")
            print(code)
            print("\n✅ Original Docstring:\n")
            print(expected)

            # Run through all prompt styles
            prompts = {
                "Zero-Shot": zero_shot_prompt(code),
                "Few-Shot": few_shot_prompt(code),
                "Chain of Thought": chain_of_thought_prompt(code),
                "Structured": structured_prompt(code)
            }

            for label, prompt in prompts.items():
                result = get_generated_docstring(prompt)
                print(f"\n🤖 {label} Prompt Result:\n")
                print(result)
                print("\n" + "=" * 70)

if __name__ == "__main__":
    process_two_functions()
