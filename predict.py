"""
Predict / inference script for the trained Prompt Improvement Model.

Usage:
    python predict.py --text "Write a poem about love"
    python predict.py --csv new_prompts.csv --text_col prompt
"""

import argparse
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import pandas as pd


def load_model(checkpoint_path: str, device: torch.device):
    """Load a trained seq2seq model from checkpoint."""
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint_path).to(device)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def improve_prompts(
    texts: list[str],
    model,
    tokenizer,
    device,
    max_input_length=512,
    max_output_length=512,
    num_beams=4,
):
    """Generate improved prompts for a list of input texts."""
    # Add task prefix
    prefixed = [f"improve prompt: {t}" for t in texts]

    encodings = tokenizer(
        prefixed,
        truncation=True,
        padding=True,
        max_length=max_input_length,
        return_tensors="pt",
    ).to(device)

    generated = model.generate(
        input_ids=encodings["input_ids"],
        attention_mask=encodings["attention_mask"],
        max_length=max_output_length,
        num_beams=num_beams,
        early_stopping=True,
    )

    results = []
    for i, text in enumerate(texts):
        improved = tokenizer.decode(generated[i], skip_special_tokens=True)
        results.append({
            "original_prompt": text,
            "improved_prompt": improved,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description="Improve prompts using trained model")
    parser.add_argument("--checkpoint", type=str, default="output/best_model",
                        help="Path to model checkpoint directory")
    parser.add_argument("--text", type=str, help="Single prompt to improve")
    parser.add_argument("--csv", type=str, help="CSV file with prompts to improve")
    parser.add_argument("--text_col", type=str, default="original_prompt",
                        help="Column name in CSV")
    parser.add_argument("--output", type=str, default="predictions.csv",
                        help="Output CSV path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥  Device: {device}")

    print(f"📦 Loading model from {args.checkpoint}...")
    model, tokenizer = load_model(args.checkpoint, device)
    print("✓ Model loaded")

    if args.text:
        # Single prediction
        results = improve_prompts([args.text], model, tokenizer, device)
        for r in results:
            print(f"\n  Original:  {r['original_prompt']}")
            print(f"\n  Improved:  {r['improved_prompt']}")

    elif args.csv:
        # Batch prediction from CSV
        df = pd.read_csv(args.csv)
        texts = df[args.text_col].astype(str).tolist()
        print(f"📂 Improving {len(texts)} prompts...")

        results = improve_prompts(texts, model, tokenizer, device)
        df["improved_prompt"] = [r["improved_prompt"] for r in results]
        df.to_csv(args.output, index=False)
        print(f"✅ Results saved to {args.output}")

    else:
        print("Please provide --text or --csv. Use --help for usage.")


if __name__ == "__main__":
    main()
