import os
import time
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from peft import get_peft_model, LoraConfig, TaskType
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score

def get_device():
    """Automatically select CUDA (Colab/HPC), MPS (Apple Silicon Mac), or CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def evaluate(model, dataloader, device):
    """Evaluate model performance using Macro-F1 and Accuracy."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    return acc, f1

def main():
    device = get_device()
    print(f"[INFO] Running pipeline on device: {device}")

    # 1. Load Tokenizer & Financial Social Media Dataset
    model_name = "ProsusAI/finbert"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print("[INFO] Loading Twitter Financial News Sentiment dataset...")
    dataset = load_dataset("zeroshot/twitter-financial-news-sentiment")

    # Subsample for rapid reproducible benchmarking (adjust or remove for full HPC run)
    train_data = dataset["train"].shuffle(seed=42).select(range(5000))
    val_data = dataset["validation"].shuffle(seed=42).select(range(1500))

    def tokenize_fn(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)
    train_tokenized = train_data.map(tokenize_fn, batched=True)
    val_tokenized = val_data.map(tokenize_fn, batched=True)

    train_tokenized.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    val_tokenized.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    train_loader = DataLoader(train_tokenized, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_tokenized, batch_size=64, shuffle=False)

    # 2. Load Pretrained Backbone & Configure LoRA (PEFT)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3, ignore_mismatched_sizes=True
    )

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["query", "key", "value", "dense"]
    )

    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()
    model.to(device)

    # 3. Baseline Zero-Shot Evaluation
    base_acc, base_f1 = evaluate(model, val_loader, device)
    print(f"[BASELINE] Pre-Adaptation -> Accuracy: {base_acc:.4f} | Macro-F1: {base_f1:.4f}")

    # 4. PyTorch Optimization & Mixed-Precision Setup
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    epochs = 4
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
    use_amp = (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # 5. Custom PyTorch Training Loop
    print("[INFO] Starting LoRA Fine-Tuning...")
    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        val_acc, val_f1 = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {total_loss/len(train_loader):.4f} | Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f}")

    elapsed = time.time() - start_time
    print(f"[SUCCESS] Training finished in {elapsed:.1f}s | F1 Improvement: +{(val_f1 - base_f1)*100:.2f}%")

    # Save LoRA adapter weights
    os.makedirs("checkpoints/shortsqueeze_lora", exist_ok=True)
    model.save_pretrained("checkpoints/shortsqueeze_lora")
    print("[INFO] LoRA adapter weights saved to checkpoints/shortsqueeze_lora")

if __name__ == "__main__":
    main()