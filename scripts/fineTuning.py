import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# --- Load fine-tuned model ---
model_path = r"C:\Users\Tyler\Downloads\qwen_full_merged\content\qwen_full_merged"

tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float32,
    device_map="cpu",
    trust_remote_code=True,
)

model.eval()

# --- Hardcoded harder functions to test ---
hard_test_functions = [
    {
        "name": "Encrypt Message",
        "code": """def encrypt_message(message, key):
    cipher = AES.new(key, AES.MODE_EAX)
    ciphertext, tag = cipher.encrypt_and_digest(message.encode())
    return cipher.nonce + tag + ciphertext"""
    },
    {
        "name": "Send Notification",
        "code": """def send_notification(user, text):
    payload = {
        "to": user.phone_number,
        "body": f"Alert for {user.name}: {text}."
    }
    send_sms(payload)"""
    },
    {
        "name": "Process Image",
        "code": """def process_image(file_path):
    img = Image.open(file_path)
    img = img.convert("L")
    img = img.resize((128, 128))
    img.save(file_path.replace(".jpg", "_processed.png"))"""
    },
    {
        "name": "Generate Invite Code",
        "code": """def generate_invite_code():
    unique = uuid.uuid4().hex
    token = secrets.token_hex(8)
    return f"{unique[:8]}-{token}" """
    },
    {
        "name": "Bad Variable Names",
        "code": """def calc(x, y, z):
    return (x * y) + (z ** 2) - (x / y)"""
    }
]

# --- Few-shot examples ---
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

# --- Corrected prompt templates ---
def zero_shot_prompt(code):
    return f"""<|im_start|>system
You are a helpful assistant that writes Python docstrings.<|im_end|>
<|im_start|>user
{code}<|im_end|>
<|im_start|>assistant
"""

def few_shot_prompt(code):
    few_shots = ""
    for ex in few_shot_examples:
        few_shots += f"Function:\n{ex['input']}\nDocstring:\n{ex['output']}\n\n"
    return f"""<|im_start|>system
You are a helpful assistant that writes Python docstrings.<|im_end|>
<|im_start|>user
{few_shots}
Function:
{code}<|im_end|>
<|im_start|>assistant
"""

def chain_of_thought_prompt(code):
    return f"""<|im_start|>system
You are a Python developer. Think step-by-step to generate a docstring.<|im_end|>
<|im_start|>user
{code}<|im_end|>
<|im_start|>assistant
"""

def structured_prompt(code):
    return f"""<|im_start|>system
You are a senior Python developer who writes professional Google-style docstrings.<|im_end|>
<|im_start|>user
{code}<|im_end|>
<|im_start|>assistant
"""

# --- Generation helper ---
def get_generated_docstring(prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False,
        temperature=0.2,
        eos_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Post-process
    if '"""' in decoded:
        parts = decoded.split('"""')
        if len(parts) >= 3:
            return '"""' + parts[1].strip() + '"""'
    return decoded.strip()

# --- Main runner ---
def run_all_tests():
    for i, test in enumerate(hard_test_functions):
        code = test["code"]
        name = test["name"]

        print(f"\n============================== TEST FUNCTION {i + 1}: {name} ==============================\n")
        print("🔹 Function Code:\n")
        print(code)

        # Prompts
        prompts = {
            "Zero-Shot": zero_shot_prompt(code),
            "Few-Shot": few_shot_prompt(code),
            "Chain of Thought": chain_of_thought_prompt(code),
            "Structured (Google-Style)": structured_prompt(code)
        }

        # Generate results
        for label, prompt in prompts.items():
            result = get_generated_docstring(prompt)
            print(f"\n🤖 {label} Prompt Result:\n")
            print(result)
            print("\n" + "=" * 70)

if __name__ == "__main__":
    run_all_tests()
