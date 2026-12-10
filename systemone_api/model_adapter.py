"""Checkpoint-backed DeciderScorer using decider.py (local path or Hugging Face Hub)."""
import os
from pathlib import Path
import sys

# Ensure repository root (containing decider.py and predict.py) is importable.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class DeciderCheckpointScorer:
    """Loads a saved Bank Decider checkpoint and scores /v1/systemone batches."""

    def __init__(self, checkpoint_ref: str | Path, *, variant: str | None = None, dequantize: bool = False):
        import torch
        from decider import load_model
        from predict import DEFAULT_VARIANT, resolve_checkpoint, select_device_and_dtype

        self._torch = torch
        self.device, dtype = select_device_and_dtype()
        active_variant = variant or os.environ.get("DECIDER_VARIANT", DEFAULT_VARIANT)
        ckpt_dir = resolve_checkpoint(str(checkpoint_ref), active_variant)

        self.model, self.collator, self.meta = load_model(
            ckpt_dir,
            self.device,
            dtype,
            dequantize=dequantize,
        )
        self.temperature = float(self.meta.get("temperature", 1.0))
        base = self.meta.get("base_model", "bank-decider").split("/")[-1]
        self.model_name = f"{base}/{ckpt_dir.name}"

    def score_batch(self, rows: list[dict]) -> tuple[list[list[float]], int]:
        with self._torch.inference_mode():
            encoded = self.collator(rows)
            input_tokens = int(encoded["attention_mask"].sum().item())
            batch = {k: v.to(self.device) for k, v in encoded.items()}
            logits = self.model(**batch).float().cpu()

        all_probs: list[list[float]] = []
        for row, row_logits in zip(rows, logits):
            n_opts = len(row["options"])
            probs = (row_logits[:n_opts] / self.temperature).softmax(-1).tolist()
            all_probs.append(probs)
        return all_probs, input_tokens
