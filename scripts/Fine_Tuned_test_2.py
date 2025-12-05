import json
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load your fine-tuned local model
model_path = r"C:\Users\Tyler\Downloads\final_merged_model\final_merged_model"
model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.float16, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# Few-shot example function
def zero_shot_prompt(code):
    return f"Generate a Python docstring for the following function:\n\n{code}\n\nOnly respond with the docstring."

# Use local model to generate docstring
def get_generated_docstring(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=128)
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated.strip()

# BLEU score calculation
def calculate_bleu(reference, prediction):
    smoothie = SmoothingFunction().method4
    reference_tokens = reference.split()
    prediction_tokens = prediction.split()
    return sentence_bleu([reference_tokens], prediction_tokens, smoothing_function=smoothie)

# Evaluate
def process_three_functions():
    dataset = load_dataset("json", data_files="../data/dataset.jsonl", split="train")
    for i in range(3):
        item = dataset[i]
        code = item["code"]
        expected = item["doc"]

        print("\n=================== FINE-TUNED MODEL FUNCTION {} ===================\n".format(i + 1))
        print("- Function Code:\n")
        print(code)
        print("\n✅ Expected Docstring:\n")
        print(expected)

        prompt = zero_shot_prompt(code)
        result = get_generated_docstring(prompt)

        print("\n🤖 Predicted Docstring:\n")
        print(result)

        bleu = calculate_bleu(expected, result)
        print("\n📏 BLEU Score: {:.4f}".format(bleu))
        print("\n" + "=" * 70)

if __name__ == "__main__":
    process_three_functions()
