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

# --- Functions to test ---
hard_test_functions = [
    {
        "name": "Encrypt Message",
        "code": (
            "def encrypt_message(message, key):\n"
            "    cipher = AES.new(key, AES.MODE_EAX)\n"
            "    ciphertext, tag = cipher.encrypt_and_digest(message.encode())\n"
            "    return cipher.nonce + tag + ciphertext"
        )
    },
    {
        "name": "Send Notification",
        "code": (
            "def send_notification(user, text):\n"
            "    payload = {\n"
            "        'to': user.phone_number,\n"
            "        'body': f'Alert for {user.name}: {text}.'\n"
            "    }\n"
            "    send_sms(payload)"
        )
    },
    {
        "name": "Process Image",
        "code": (
            "def process_image(file_path):\n"
            "    img = Image.open(file_path)\n"
            "    img = img.convert('L')\n"
            "    img = img.resize((128, 128))\n"
            "    img.save(file_path.replace('.jpg', '_processed.png'))"
        )
    },
    {
        "name": "Generate Invite Code",
        "code": (
            "def generate_invite_code():\n"
            "    unique = uuid.uuid4().hex\n"
            "    token = secrets.token_hex(8)\n"
            "    return f\"{unique[:8]}-{token}\""
        )
    },
    {
        "name": "Bad Variable Names",
        "code": (
            "def calc(x, y, z):\n"
            "    return (x * y) + (z ** 2) - (x / y)"
        )
    }
]

# --- Two few-shot examples with full Google-style docstrings ---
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
    >>> greet("Alice")
    "Hello Alice"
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

# --- System prompt for detailed docstrings ---
SYSTEM_PROMPT = (
    "<|im_start|>system\n"
    "You are a senior Python engineer. Generate a **thorough Google-style**\n"
    "docstring for each function. Include:\n"
    "  - Summary\n"
    "  - Args with types and descriptions\n"
    "  - Returns with type and description\n"
    "  - Raises (if any)\n"
    "  - Example usage\n"
    "Output **only** the docstring wrapped in triple quotes.\n"
    "<|im_end|>\n\n"
)

def build_prompt(code: str) -> str:
    prompt = SYSTEM_PROMPT
    # insert few-shot
    for ex in few_shot_examples:
        prompt += (
            "<|im_start|>user\n"
            f"{ex['input']}\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            f"{ex['output']}\n"
            "<|im_end|>\n\n"
        )
    # now the real function
    prompt += (
        "<|im_start|>user\n"
        f"{code}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return prompt

def extract_docstring(text: str) -> str:
    if '"""' not in text:
        raise RuntimeError("No triple-quoted docstring found.")
    parts = text.split('"""')
    if len(parts) < 3:
        raise RuntimeError("Unexpected docstring format.")
    # take the last triple-quoted block
    return '"""' + parts[-2].strip() + '"""'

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

def run_tests():
    for i, fn in enumerate(hard_test_functions, start=1):
        print(f"\n===== DETAILED TEST {i}: {fn['name']} =====\n")
        print(fn["code"] + "\n")
        doc = generate_docstring(fn["code"])
        print("🤖 Detailed Docstring:\n", doc)
        print("\n" + "="*80)

if __name__ == "__main__":
    run_tests()
