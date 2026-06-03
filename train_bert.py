"""
Fine-tune BERT for text classification on AMD GPU.

Usage:
    python train_bert.py --model bert-base-uncased --dataset imdb --epochs 3
    python train_bert.py --model bert-base-uncased --dataset data/my_data.csv --epochs 5
"""

import argparse
import time
import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import get_linear_schedule_with_warmup
from data_utils import load_dataset_from_args


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = BertTokenizer.from_pretrained(args.model)
    model = BertForSequenceClassification.from_pretrained(
        args.model, num_labels=args.num_labels
    ).to(device)

    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    train_data, val_data = load_dataset_from_args(args, tokenizer)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    # mixed precision scaler
    scaler = torch.amp.GradScaler("cuda") if args.fp16 else None

    best_val_loss = float("inf")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        start_time = time.time()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            if args.fp16:
                with torch.amp.autocast("cuda"):
                    outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()
            total_loss += loss.item()

            if (step + 1) % 100 == 0:
                avg = total_loss / (step + 1)
                print(f"  Step {step+1}/{len(train_loader)}  Loss: {avg:.4f}")

        epoch_time = time.time() - start_time
        avg_train_loss = total_loss / len(train_loader)

        # Validation
        val_loss = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}/{args.epochs}  Train Loss: {avg_train_loss:.4f}  Val Loss: {val_loss:.4f}  Time: {epoch_time:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(f"checkpoints/bert-finetuned-best")
            tokenizer.save_pretrained(f"checkpoints/bert-finetuned-best")
            print(f"  Saved best model (val_loss={val_loss:.4f})")


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()
    return total_loss / len(loader)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="bert-base-uncased")
    parser.add_argument("--dataset", default="imdb")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--num-labels", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()
    train(args)
