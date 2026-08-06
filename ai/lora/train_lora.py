"""
FinSight AI — LoRA Fine-tuning (CPU-friendly)
================================================
Fine-tunes a SMALL instruct model (Qwen2.5-0.5B-Instruct, ~0.5B params) with
LoRA adapters, using training data exported from our own FinSight sentiment
tables (export_training_data.py).

Γιατί Qwen2.5-0.5B και όχι Llama 3.2 (3B): χωρίς GPU, ακόμα και με LoRA
(που εκπαιδεύει μόνο ένα μικρό ποσοστό των παραμέτρων), κάθε forward/backward
pass περνάει μέσα από ΟΛΟ το δίκτυο — σε ένα 3B μοντέλο αυτό είναι πολύ αργό
σε CPU (ώρες). Ένα 0.5B μοντέλο κάνει το ίδιο exercise εφικτό σε λεπτά,
διατηρώντας την ίδια ακριβώς λογική/κώδικα που θα χρησιμοποιούσες και σε
μεγαλύτερο μοντέλο αν είχες GPU.

Τι κάνει το LoRA εδώ, τεχνικά:
- Παγώνει ΟΛΑ τα αρχικά weights του base model (δεν αλλάζουν καθόλου)
- Προσθέτει μικρούς, εκπαιδεύσιμους πίνακες (rank=8) μέσα στα attention
  projection layers (q_proj, v_proj) — αυτοί είναι οι μόνοι που εκπαιδεύονται
- Το αποτέλεσμα (~0.5% των συνολικών παραμέτρων) αποθηκεύεται ξεχωριστά ως
  "adapter" — μπορείς να το φορτώσεις πάνω στο ίδιο base model όποτε θες,
  χωρίς να χρειάζεται να αποθηκεύσεις ξανά ολόκληρο το μοντέλο
"""

import json
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    TrainingArguments, Trainer, default_data_collator,
)
from peft import LoraConfig, get_peft_model, TaskType

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATA_PATH = "/app/training_data.jsonl"
OUTPUT_DIR = "/app/lora_adapter"


def format_example(example, tokenizer):
    """Φτιάχνει το πλήρες training text: prompt + completion, χρησιμοποιώντας
    το chat template του μοντέλου (ώστε να ταιριάζει με το πώς εκπαιδεύτηκε
    αρχικά το instruct μοντέλο)."""
    messages = [
        {"role": "system", "content": "You are a financial sentiment classifier. "
                                        "Respond with ONLY a JSON object: "
                                        '{"sentiment": "POSITIVE|NEGATIVE|NEUTRAL", '
                                        '"recommendation": "BUY|SELL|HOLD"}'},
        {"role": "user", "content": example["prompt"]},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    full_text = prompt_text + example["completion"] + tokenizer.eos_token
    return {"text": full_text, "prompt_text": prompt_text}


def tokenize_and_mask(example, tokenizer, max_length=256):
    """Tokenize το πλήρες κείμενο ΜΕ σταθερό padding (max_length) — έτσι
    κάθε παράδειγμα έχει ΑΚΡΙΒΩΣ το ίδιο μήκος, και ο collator μπορεί να τα
    στοιβάξει σε ένα batch χωρίς πρόβλημα διαστάσεων. Μασκάρει (label=-100)
    τόσο τα prompt tokens όσο και τα padding tokens — το loss υπολογίζεται
    ΜΟΝΟ πάνω στο πραγματικό completion (το JSON), ποτέ πάνω σε ερώτηση ή
    "γέμισμα"."""
    full = tokenizer(example["text"], truncation=True, max_length=max_length,
                      padding="max_length")
    prompt_only = tokenizer(example["prompt_text"], truncation=True, max_length=max_length)
    prompt_len = len(prompt_only["input_ids"])

    labels = full["input_ids"].copy()
    labels[:prompt_len] = [-100] * prompt_len
    # Μασκάρουμε και τα padding tokens (όπου attention_mask == 0)
    labels = [tok if mask == 1 else -100 for tok, mask in zip(labels, full["attention_mask"])]
    full["labels"] = labels
    return full


def main():
    print(f"[train_lora] Loading base model: {BASE_MODEL} (CPU) ...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)

    # --- LoRA config ---
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,                          # rank — μέγεθος των adapter πινάκων. Μεγαλύτερο = πιο εκφραστικό, πιο αργό.
        lora_alpha=16,                # scaling factor — συνήθως 2x το r
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],  # πού μπαίνουν οι adapters (attention projections)
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()   # δείχνει πόσο μικρό ποσοστό εκπαιδεύεται

    # --- Dataset ---
    print(f"[train_lora] Loading training data from {DATA_PATH} ...")
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")
    dataset = dataset.map(lambda ex: format_example(ex, tokenizer))
    dataset = dataset.map(lambda ex: tokenize_and_mask(ex, tokenizer),
                           remove_columns=dataset.column_names)

    print(f"[train_lora] Training examples: {len(dataset)}")

    # --- Training ---
    training_args = TrainingArguments(
        output_dir="/app/checkpoints",
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=5,
        save_strategy="no",           # δεν χρειαζόμαστε ενδιάμεσα checkpoints εδώ
        report_to="none",
        use_cpu=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=default_data_collator,
    )

    print("[train_lora] Starting training (this will take a while on CPU)...")
    trainer.train()

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"[train_lora] Done. LoRA adapter saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()