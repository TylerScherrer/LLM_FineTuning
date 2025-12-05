from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Your local model path
model_path = r"C:\Users\Tyler\Downloads\qwen_full_merged\content\qwen_full_merged"

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# Load the model
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float32,    # ✅ Force float32 for CPU
    device_map="cpu",             # ✅ CPU only
    trust_remote_code=True,       # ✅ Allow QwenForCausalLM
)

model.eval()

# 🧠 Example function to test
function_code = """
def calculate_area(radius):
    return 3.1415 * radius * radius
"""

# Prepare the prompt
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
    do_sample=False,
    temperature=0.2,
    eos_token_id=tokenizer.eos_token_id,
)

# Decode output
decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

# Post-process to extract the clean docstring
if '"""' in decoded:
    parts = decoded.split('"""')
    if len(parts) >= 3:
        final_docstring = '"""' + parts[1].strip() + '"""'
    else:
        final_docstring = decoded.strip()
else:
    final_docstring = decoded.strip()

# Print the final generated docstring
print("\n=== Generated Docstring ===\n")
print(final_docstring)
