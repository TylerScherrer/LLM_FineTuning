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

# --- Hard test functions ---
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

# --- BETTER few-shot examples (outputs WITHOUT triple-quotes) ---
better_few_shot_examples = [
    {
        "input": (
            "def encrypt_message(message, key):\n"
            "    cipher = AES.new(key, AES.MODE_EAX)\n"
            "    ciphertext, tag = cipher.encrypt_and_digest(message.encode())\n"
            "    return cipher.nonce + tag + ciphertext"
        ),
        "output": "Encrypt a message using AES encryption with the given key."
    },
    {
        "input": (
            "def generate_invite_code():\n"
            "    unique = uuid.uuid4().hex\n"
            "    token = secrets.token_hex(8)\n"
            "    return f\"{unique[:8]}-{token}\""
        ),
        "output": "Generate a secure invite code using UUID and random token."
    },
    {
        "input": (
            "def process_image(file_path):\n"
            "    img = Image.open(file_path)\n"
            "    img = img.convert('L')\n"
            "    img = img.resize((128, 128))\n"
            "    img.save(file_path.replace('.jpg', '_processed.png'))"
        ),
        "output": "Convert an image to grayscale, resize it to 128×128, and save the new image."
    }
]

# --- TIGHT system prompt (forces only triple-quoted docstring) ---
SYSTEM_PROMPT = (
    "<|im_start|>system\n"
    "You are a helpful assistant that writes Python docstrings.\n"
    "When you reply, output *only* a single Python docstring wrapped in triple quotes (\"\"\"Doc\"\"\").\n"
    "Do not output any explanation, code examples, or extra text.\n"
    "<|im_end|>\n\n"
)

# --- Build few-shot prompt ---
def few_shot_prompt(code: str) -> str:
    prompt = SYSTEM_PROMPT
    for ex in better_few_shot_examples:
        prompt += (
            "<|im_start|>user\n"
            f"{ex['input']}\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            f'"""{ex["output"]}"""\n'
            "<|im_end|>\n\n"
        )
    prompt += (
        "<|im_start|>user\n"
        "### Now generate a docstring for this function:\n"
        f"{code}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return prompt

# --- Generate and strictly parse docstring ---
def get_generated_docstring(prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False,
        temperature=0.2,
        eos_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if '"""' not in decoded:
        raise RuntimeError("Model did not return triple-quoted docstring.")
    parts = decoded.split('"""')
    if len(parts) < 3:
        raise RuntimeError("Unexpected triple-quote format.")
    generated = parts[-2].strip()
    return f'"""{generated}"""'

# --- Main runner ---
def run_all_tests():
    for idx, test in enumerate(hard_test_functions, start=1):
        code = test["code"]
        name = test["name"]
        print(f"\n===== TEST {idx}: {name} =====\n")
        print(code + "\n")
        prompt = few_shot_prompt(code)
        doc = get_generated_docstring(prompt)
        print("🤖 Few-Shot Result:\n", doc)
        print("\n" + "=" * 80)

if __name__ == "__main__":
    run_all_tests()
