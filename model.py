"""
Model wrapper for prompt improvement.
Uses a pre-trained T5 (or similar seq2seq) model for text-to-text generation.
"""

from transformers import AutoModelForSeq2SeqLM


def load_model(model_name: str):
    """Load a pre-trained seq2seq model for fine-tuning."""
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total params:     {total_params:,}")
    print(f"   Trainable params: {trainable_params:,}")

    return model