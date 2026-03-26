"""
Training script for the Prompt Improvement Model (T5 seq2seq).

Usage:
    python train.py                                    # Use defaults
    python train.py --csv data.csv                     # Override CSV path
    python train.py --epochs 5 --lr 3e-4 --batch_size 8
"""

import argparse
import json
import os
import time

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from config import DataConfig, ModelConfig, TrainConfig
from dataset import load_and_prepare
from model import load_model


# ─── Helpers ─────────────────────────────────────────────────────────

def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        try:
            # Check if GPU compute capability is supported by this PyTorch build
            major, minor = torch.cuda.get_device_capability()
            cap = f"{major}.{minor}"
            # sm_120 (RTX 50-series) needs PyTorch nightly
            supported_caps = [(5,0),(6,0),(6,1),(7,0),(7,5),(8,0),(8,6),(9,0)]
            if (major, minor) not in supported_caps and major > 9:
                raise RuntimeError(f"GPU compute capability sm_{major}{minor} not supported")
            # Also run a real operation to be sure
            a = torch.randn(2, 2, device="cuda")
            _ = torch.matmul(a, a)
            return torch.device("cuda")
        except RuntimeError as e:
            print(f"⚠️  CUDA unavailable for this GPU: {e}")
            print("   Falling back to CPU.")
            print("   To enable GPU: pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128")
    return torch.device("cpu")


# ─── Training Loop ───────────────────────────────────────────────────

def train_one_epoch(model, dataloader, optimizer, scheduler, device, cfg):
    model.train()
    total_loss = 0.0

    for step, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = outputs.loss / cfg.gradient_accumulation_steps
        total_loss += loss.item()

        loss.backward()

        if (step + 1) % cfg.gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if (step + 1) % cfg.log_every_n_steps == 0:
            print(f"    Step {step + 1}/{len(dataloader)}, Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(dataloader)
    return avg_loss


# ─── Evaluation Loop ────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0.0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        total_loss += outputs.loss.item()

    avg_loss = total_loss / len(dataloader)
    return avg_loss


# ─── Main ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train Prompt Improvement Model")
    parser.add_argument("--train_csv", type=str, help="Path to training CSV")
    parser.add_argument("--val_csv", type=str, help="Path to validation CSV")
    parser.add_argument("--model", type=str, help="HuggingFace model name")
    parser.add_argument("--epochs", type=int, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, help="Batch size")
    parser.add_argument("--lr", type=float, help="Learning rate")
    parser.add_argument("--output_dir", type=str, help="Output directory")
    parser.add_argument("--no_extra", action="store_true", help="Skip extra dataset")
    args = parser.parse_args()

    # Build configs with CLI overrides
    data_cfg = DataConfig()
    if args.train_csv:
        data_cfg.train_csv = args.train_csv
    if args.val_csv:
        data_cfg.val_csv = args.val_csv
    if args.no_extra:
        data_cfg.use_extra_data = False

    model_cfg = ModelConfig()
    if args.model:
        model_cfg.model_name = args.model

    train_cfg = TrainConfig()
    if args.epochs:
        train_cfg.epochs = args.epochs
    if args.batch_size:
        train_cfg.batch_size = args.batch_size
    if args.lr:
        train_cfg.learning_rate = args.lr
    if args.output_dir:
        train_cfg.output_dir = args.output_dir

    set_seed(train_cfg.seed)
    device = get_device()
    print(f"🖥  Device: {device}")

    # ── Data ──────────────────────────────────────────────────
    print("\n📂 Loading dataset...")
    train_dataset, val_dataset, tokenizer = load_and_prepare(
        data_cfg, model_cfg.model_name
    )

    train_loader = DataLoader(train_dataset, batch_size=train_cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=train_cfg.batch_size)

    # ── Model ─────────────────────────────────────────────────
    print(f"\n🧠 Loading model: {model_cfg.model_name}")
    prompt_model = load_model(model_cfg.model_name).to(device)

    # ── Optimizer & Scheduler ─────────────────────────────────
    optimizer = AdamW(
        prompt_model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
    )
    total_steps = len(train_loader) * train_cfg.epochs
    warmup_steps = int(total_steps * train_cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # ── Training ──────────────────────────────────────────────
    os.makedirs(train_cfg.output_dir, exist_ok=True)
    best_val_loss = float("inf")
    patience_counter = 0
    history = []

    print(f"\n🚀 Training for {train_cfg.epochs} epochs...\n")
    for epoch in range(1, train_cfg.epochs + 1):
        start = time.time()

        train_loss = train_one_epoch(
            prompt_model, train_loader, optimizer, scheduler, device, train_cfg
        )
        val_loss = evaluate(prompt_model, val_loader, device)

        elapsed = time.time() - start

        print(f"  Epoch {epoch}/{train_cfg.epochs}  ({elapsed:.1f}s)")
        print(f"    Train Loss: {train_loss:.4f}")
        print(f"    Val   Loss: {val_loss:.4f}")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_path = os.path.join(train_cfg.output_dir, "best_model")
            prompt_model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            print(f"    ✅ Best model saved (Val Loss: {val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= train_cfg.early_stopping_patience:
                print(f"\n⏹  Early stopping at epoch {epoch}")
                break

    # Save training history
    with open(os.path.join(train_cfg.output_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # ── Generate a sample to show it works ────────────────────
    print("\n" + "=" * 60)
    print("📝 Sample generation from validation set:")
    print("=" * 60)
    prompt_model.eval()
    sample = val_dataset[0]
    input_ids = sample["input_ids"].unsqueeze(0).to(device)

    with torch.no_grad():
        generated = prompt_model.generate(
            input_ids,
            max_length=256,
            num_beams=4,
            early_stopping=True,
        )

    original = tokenizer.decode(sample["input_ids"], skip_special_tokens=True)
    improved = tokenizer.decode(generated[0], skip_special_tokens=True)
    print(f"  Input:  {original[:200]}...")
    print(f"  Output: {improved[:200]}...")

    print(f"\n✅ Done! Model saved to '{train_cfg.output_dir}/best_model/'")
    print(f"   Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
