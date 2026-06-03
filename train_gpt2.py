"""
Fine-tune GPT-2 for causal language modeling on AMD GPU.

Usage:
    python train_gpt2.py --model gpt2 --dataset wikitext --epochs 5
"""

import argparse
import time
import torch
from torch.utils.data import DataLoader
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from transformers import get_linear_schedule_with_warmup
from data_utils import load_dataset_from_args


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = GPT2Tokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token  # GPT-2 doesn't have pad token

    model = GPT2LMHeadModel.from_pretrained(args.model).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    train_data, val_data = load_dataset_from_args(args, tokenizer)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        start_time = time.time()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            if args.gradient_accumulation > 1:
                loss = loss / args.gradient_accumulation

            loss.backward()

            if (step + 1) % args.gradient_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            total_loss += loss.item() * args.gradient_accumulation

            if (step + 1) % 50 == 0:
                avg = total_loss / (step + 1)
                print(f"  Step {step+1}/{len(train_loader)}  Loss: {avg:.4f}")

        epoch_time = time.time() - start_time
        avg_loss = total_loss / len(train_loader)
        val_loss = evaluate(model, val_loader, device)
        ppl = torch.exp(torch.tensor(val_loss)).item()
        print(f"Epoch {epoch+1}/{args.epochs}  Train Loss: {avg_loss:.4f}  Val Loss: {val_loss:.4f}  PPL: {ppl:.2f}  Time: {epoch_time:.1f}s")

        model.save_pretrained(f"checkpoints/gpt2-finetuned-epoch{epoch+1}")
        tokenizer.save_pretrained(f"checkpoints/gpt2-finetuned-epoch{epoch+1}")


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
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--dataset", default="wikitext")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    args = parser.parse_args()
    train(args)
