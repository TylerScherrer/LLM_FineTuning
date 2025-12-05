from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load BASE (not fine-tuned) Qwen1.5-0.5B-Chat directly from Huggingface
model_name = "Qwen/Qwen1.5-0.5B-Chat"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,  # Use float32 for CPU
    device_map="cpu",           # CPU only
    trust_remote_code=True,     # Required for Qwen
)

model.eval()

# 🧠 Example function to test (same as fine-tuned)
function_code = """
def calculate_area(radius):
    return 3.1415 * radius * radius
"""

# Prepare the same style of prompt
prompt = f"""<|im_start|>system
You are a helpful assistant that writes Python docstrings.<|im_end|>
<|im_start|>user
{function_code}<|im_end|>
<|im_start|>assistant
"""

# Tokenize input
inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)

# Generate output
outputs = model.generate(
    **inputs,
    max_new_tokens=128,
    do_sample=False,            # Match settings from your fine-tuned run
    temperature=0.2,
    eos_token_id=tokenizer.eos_token_id,
)

# Decode output
decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

# Post-process to extract docstring cleanly
if '"""' in decoded:
    parts = decoded.split('"""')
    if len(parts) >= 3:
        final_docstring = '"""' + parts[1].strip() + '"""'
    else:
        final_docstring = decoded.strip()
else:
    final_docstring = decoded.strip()

# Print the generated docstring
print("\n=== BASE MODEL Generated Docstring ===\n")
print(final_docstring)
