import json
import ollama

# Hardcoded path to your dataset
jsonl_path = "../data/dataset.jsonl"

'''
Llama3:8b: Documents code well and provides detailed information 
on the structuring of docstrings 

Qwen2.5-Coder:0.5b: Gave clear and short responses without providing unnecessary extra output. 
NOTE: runtime was about 10% of the Llama models 

Llama2:7b: Gave structured and to the point responses. 
However, this process took the longest time to run 
'''

MODEL = "qwen2.5-coder:0.5b"
#MODEL = "llama3:8b" #4.7GB
#MODEL = "qwen2.5-coder:0.5b" #531MB
#MODEL = "llama2:7b" #3.8GB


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

# Run the prompt through Ollama
def get_generated_docstring(prompt):
    try:
        response = ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}]
        )
        return response['message']['content'].strip()
    except Exception as e:
        return f"ERROR: {e}"

# Run all prompts on the first 2 dataset entries
def process_two_functions():
    with open(jsonl_path, "r", encoding="utf-8") as file:
        for i, line in enumerate(file):
            if i >= 1:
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