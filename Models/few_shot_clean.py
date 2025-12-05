import json
from pathlib import Path

# === Input and output paths ===
input_path = Path("few_shot_dataset.jsonl")  # Update path if needed
output_path = Path("few_shot_dataset_cleaned.jsonl")

# === Validation for few-shot docstring entries ===
def is_valid_docstring(docstring: str) -> bool:
    if not docstring:
        return False
    if '"""' not in docstring:
        return False
    if "assistant" in docstring.lower():
        return False
    if len(docstring.strip()) < 10:
        return False
    # Filter hallucinations like "Return a personalized greeting message" if not fitting
    if "greeting" in docstring.lower() or "hello" in docstring.lower():
        return False
    return True

def clean_few_shot_dataset():
    total = 0
    kept = 0

    if not input_path.exists():
        print(f"❌ File not found: {input_path}")
        return

    with input_path.open("r", encoding="utf-8") as infile, output_path.open("w", encoding="utf-8") as outfile:
        for line in infile:
            total += 1
            try:
                sample = json.loads(line)
                docstring = sample.get("variants", {}).get("few_shot", None)
                if is_valid_docstring(docstring):
                    json.dump(sample, outfile)
                    outfile.write("\n")
                    kept += 1
                else:
                    print(f"🗑 Skipped invalid docstring at line {total}")
            except Exception as e:
                print(f"⚠️ Error parsing line {total}: {e}")

    print(f"\n✅ Cleaning complete. Kept {kept}/{total} valid entries.")
    print(f"💾 Cleaned file saved to: {output_path.resolve()}")

if __name__ == "__main__":
    clean_few_shot_dataset()
