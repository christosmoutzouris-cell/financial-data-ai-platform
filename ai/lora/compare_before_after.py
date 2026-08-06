"""
FinSight AI — Before/After LoRA Comparison
=============================================
Ρωτάει το ΙΔΙΟ σύνολο test headlines σε δύο εκδοχές του μοντέλου:
  1. Base model (Qwen2.5-0.5B-Instruct), ΧΩΡΙΣ few-shot παραδείγματα
  2. Base model + LoRA adapter (μετά το training)

Σκοπός: να δεις αν το fine-tuning "έμαθε" να απαντάει σωστά/σε σωστό JSON
format ΧΩΡΙΣ να χρειάζεται τα 5 few-shot παραδείγματα που έδινε το
llm_sentiment.py σε κάθε κλήση. Αν η διαφορά είναι εμφανής, βλέπεις με τα
μάτια σου τι σημαίνει πρακτικά "η γνώση μπήκε μέσα στα weights".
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

SYSTEM_PROMPT = (
    'You are a financial sentiment classifier. Respond with ONLY a JSON object: '
    '{"sentiment": "POSITIVE|NEGATIVE|NEUTRAL", "recommendation": "BUY|SELL|HOLD"}'
)


def ask(model, tokenizer, headline: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Classify this financial headline: {headline}"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    generated = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return generated.strip()


def main():
    print(f"[compare] Loading base model {BASE_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)

    print("\n" + "=" * 70)
    print("BEFORE fine-tuning (base model, no few-shot examples)")
    print("=" * 70)
    for headline in TEST_HEADLINES:
        answer = ask(base_model, tokenizer, headline)
        print(f"\n[{headline}]\n  -> {answer}")

    print(f"\n[compare] Loading LoRA adapter from {ADAPTER_PATH} ...")
    tuned_model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

    print("\n" + "=" * 70)
    print("AFTER fine-tuning (base model + LoRA adapter, still no few-shot)")
    print("=" * 70)
    for headline in TEST_HEADLINES:
        answer = ask(tuned_model, tokenizer, headline)
        print(f"\n[{headline}]\n  -> {answer}")


if __name__ == "__main__":
    main()
