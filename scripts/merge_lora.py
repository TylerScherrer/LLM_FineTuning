from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os

# === SETTINGS ===

# The base model you want to merge into
BASE_MODEL = "meta-llama/Llama-2-7b-chat-hf"   # huggingface version of llama2-7b-chat
# Note: you must have permission / access token if downloading this (we can tweak if needed)

# Your fine-tuned adapter (LoRA) path
ADAPTER_PATH = "C:/Users/Tyler/Downloads/fine_tuned_llama2_model/fine_tuned_llama2_model"

# Where to save the fully merged model
OUTPUT_DIR = "C:/Users/Tyler/Downloads/merged_llama2_docgen"

# Whether to load in 8-bit/4-bit mode (for saving RAM) – recommend False when merging
LOAD_IN_4BIT = False

# === LOAD BASE MODEL ===

print("🔵 Loading base model...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,  # make it float16 for faster merging
    device_map="auto",
    low_cpu_mem_usage=True,
)

# === LOAD YOUR LoRA ADAPTER ===

print("🟢 Loading LoRA adapter...")
model.load_adapter(ADAPTER_PATH, "lora")

# === MERGE EVERYTHING ===

print("🟡 Merging LoRA into base model...")
model = model.merge_and_unload()

# === SAVE FINAL FULL MODEL ===

print(f"📝 Saving merged model to {OUTPUT_DIR} ...")
model.save_pretrained(OUTPUT_DIR)

print("✅ Done! Merged model is ready.")
