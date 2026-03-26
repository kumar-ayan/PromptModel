"""
Configuration for prompt improvement model training.
Update these values to match your dataset and training needs.
"""

from dataclasses import dataclass


@dataclass
class DataConfig:
    """Dataset configuration."""
    # ── Primary train/val CSVs (same schema) ──────────────────
    train_csv: str = "dataset/labeled_train_final.csv"
    val_csv: str = "dataset/labeled_validation_final.csv"
    input_column: str = "original_prompt"        # Column with the original prompt
    target_column: str = "improved_instruction"  # Column with the improved prompt

    # ── Extra dataset (different schema, merged automatically) ─
    extra_csv: str = "dataset/prompt_examples_dataset.csv"
    extra_input_column: str = "bad_prompt"        # Maps to input
    extra_target_column: str = "good_prompt"      # Maps to target
    use_extra_data: bool = True                   # Set False to skip extra data

    max_input_length: int = 512                   # Max token length for input
    max_target_length: int = 512                  # Max token length for target
    seed: int = 42


@dataclass
class ModelConfig:
    """Model configuration."""
    model_name: str = "t5-small"                 # Pre-trained seq2seq model
    # Options: "t5-small", "t5-base", "google/flan-t5-small", etc.


@dataclass
class TrainConfig:
    """Training configuration."""
    output_dir: str = "output"                   # Where to save the trained model
    epochs: int = 3                              # Number of training epochs
    batch_size: int = 4                          # Batch size (reduce if OOM)
    learning_rate: float = 3e-4                  # Learning rate for T5
    weight_decay: float = 0.01                   # Weight decay for AdamW
    warmup_ratio: float = 0.1                    # Warmup ratio
    gradient_accumulation_steps: int = 4         # Effective batch = batch_size * this
    max_grad_norm: float = 1.0                   # Gradient clipping
    save_best_only: bool = True                  # Save only the best checkpoint
    early_stopping_patience: int = 3             # Early stopping patience
    fp16: bool = False                           # Mixed precision training
    log_every_n_steps: int = 50                  # Log frequency
    seed: int = 42
