"""
FinSight AI — Before/After LoRA Comparison (Vague Prompt Version)
=====================================================================
Ίδιο σκεπτικό με το compare_before_after.py, αλλά με ΑΣΑΦΕΣ system prompt
(χωρίς ρητό JSON schema) — ώστε το base model να ΜΗΝ μπορεί απλά να
ακολουθήσει ρητή οδηγία format, και να φανεί καθαρότερα τι πραγματικά
"έμαθε" ο LoRA adapter από το training data, όχι από instruction-following.

ΔΕΝ ξανατρέχει training — φορτώνει τον ήδη αποθηκευμένο adapter από
/app/lora_adapter (mount με -v όπως και πριν).
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = "/app/lora_adapter"

TEST_HEADLINES = [
    "Company slashes workforce by 15% amid restructuring",
    "Quarterly profit beats Wall Street expectations",
    "Regulators launch formal antitrust probe",
    "Stock closes unchanged after uneventful trading day",
    "New product line drives record breaking sales",
]

# Σκόπιμα ΑΣΑΦΕΣ — καμία αναφορά σε JSON, σε "sentiment", σε "recommendation",
# σε επιτρεπτές τιμές. Μόνο ο ρόλος.
VAGUE_SYSTEM_PROMPT = "You are a financial analyst reviewing news headlines."


def ask(model, tokenizer, headline: str) -> str:
    messages = [
        {"role": "system", "content": VAGUE_SYSTEM_PROMPT},
        {"role": "user", "content": headline},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    generated = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return generated.strip()


def main():
    print(f"[compare_vague] Loading base model {BASE_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)

    print("\n" + "=" * 70)
    print("BEFORE fine-tuning (base model, VAGUE prompt, no JSON schema given)")
    print("=" * 70)
    for headline in TEST_HEADLINES:
        answer = ask(base_model, tokenizer, headline)
        print(f"\n[{headline}]\n  -> {answer}")

    print(f"\n[compare_vague] Loading LoRA adapter from {ADAPTER_PATH} ...")
    tuned_model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

    print("\n" + "=" * 70)
    print("AFTER fine-tuning (base model + LoRA adapter, SAME vague prompt)")
    print("=" * 70)
    for headline in TEST_HEADLINES:
        answer = ask(tuned_model, tokenizer, headline)
        print(f"\n[{headline}]\n  -> {answer}")


if __name__ == "__main__":
    main()