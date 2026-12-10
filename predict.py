"""Load a saved checkpoint (local path or Hugging Face Hub) and classify requests in CLI."""
import argparse
import json
from pathlib import Path

import torch

from decider import load_model

DEFAULT_HF_REPO = "vovcik007/bank-decider"
DEFAULT_VARIANT = "qwen3.5-2b-r2-a4"


def resolve_checkpoint(checkpoint: str, variant: str) -> Path:
    local = Path(checkpoint)
    if local.exists():
        if (local / "model.json").is_file():
            return local
        candidate = local / variant
        if (candidate / "model.json").is_file():
            return candidate
        raise FileNotFoundError(f"model.json not found in {local} or {candidate}")

    from huggingface_hub import snapshot_download

    downloaded = Path(
        snapshot_download(
            repo_id=checkpoint,
            allow_patterns=[f"{variant}/*"],
        )
    )
    ckpt_dir = downloaded / variant
    if not (ckpt_dir / "model.json").is_file():
        raise FileNotFoundError(f"Variant '{variant}' not found in Hugging Face repo '{checkpoint}'.")
    return ckpt_dir


def select_device_and_dtype(force_cpu: bool = False):
    if not force_cpu and torch.cuda.is_available():
        device = torch.device("cuda:0")
        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported(including_emulation=False)
            else torch.float16
        )
        return device, dtype
    if not force_cpu and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    return torch.device("cpu"), torch.float32


@torch.inference_mode()
def classify(model, collator, request, device, temperature=1.0):
    options = request["options"]
    if not 2 <= len(options) <= 12 or len({o["key"] for o in options}) != len(options):
        raise ValueError("Supply 2–12 options with unique keys.")
    batch = {key: value.to(device) for key, value in collator([request]).items()}
    logits = model(**batch)[0]
    values = (logits / temperature).softmax(-1).cpu().tolist()
    best = max(range(len(values)), key=values.__getitem__)
    return {
        "choice": options[best]["key"],
        "probabilities": dict(zip([o["key"] for o in options], values)),
        "confidence": values[best],
        "generated_tokens": 0,
    }


def read_interactive_request() -> dict | None:
    print("\n--- Новий запит (порожній рядок для виходу) ---")
    state = input("Звернення клієнта: ").strip()
    if not state:
        return None
    question = input("Критерій / запитання [Яка основна мета звернення?]: ").strip()
    if not question:
        question = "Яка основна мета звернення?"
    print("Вводь варіанти у форматі 'ключ: опис' (мінімум 2, порожній рядок завершує введення).")
    print("Натисни Enter одразу без введення, щоб використати noul (true: Так / false: Ні).")
    options = []
    while len(options) < 12:
        line = input(f"Варіант {len(options) + 1}: ").strip()
        if not line:
            break
        if ":" in line:
            key, desc = line.split(":", 1)
            key, desc = key.strip(), desc.strip()
        else:
            key, desc = f"opt_{len(options) + 1}", line
        if not key or not desc:
            print("Ключ і опис не можуть бути порожніми.")
            continue
        options.append({"key": key, "description": desc})
    if not options:
        options = [
            {"key": "true", "description": "Так"},
            {"key": "false", "description": "Ні"},
        ]
    return {"state": state, "question": question, "options": options}


def main():
    parser = argparse.ArgumentParser(description="Bank Decider CLI inference")
    parser.add_argument(
        "checkpoint",
        nargs="?",
        default=DEFAULT_HF_REPO,
        help=f"Local checkpoint path or Hugging Face repo id (default: {DEFAULT_HF_REPO}).",
    )
    parser.add_argument(
        "request",
        nargs="?",
        type=Path,
        help="Path to JSON request file. If omitted, runs interactive console mode.",
    )
    parser.add_argument(
        "--variant",
        default=DEFAULT_VARIANT,
        help=f"Checkpoint subfolder when loading from HF repo (default: {DEFAULT_VARIANT}).",
    )
    parser.add_argument("--interactive", action="store_true", help="Run interactive console prompt.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    parser.add_argument("--no-quant", action="store_true", help="Load base model in FP16/BF16/FP32 without NF4.")
    parser.add_argument(
        "--dequantize",
        action="store_true",
        help="Expand NF4 base weights in memory before inference.",
    )
    args = parser.parse_args()

    device, dtype = select_device_and_dtype(force_cpu=args.cpu)
    ckpt_dir = resolve_checkpoint(args.checkpoint, args.variant)
    quantized = False if args.no_quant else None
    print(f"Loading checkpoint from {ckpt_dir} on {device} ({dtype})...")
    model, collator, meta = load_model(
        ckpt_dir, device, dtype, dequantize=args.dequantize, quantized=quantized
    )
    temperature = float(meta.get("temperature", 1.0))
    print(f"Model ready (temperature={temperature:.4f}).")

    if args.request and not args.interactive:
        request = json.loads(args.request.read_text(encoding="utf-8"))
        result = classify(model, collator, request, device, temperature)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    while True:
        request = read_interactive_request()
        if request is None:
            break
        result = classify(model, collator, request, device, temperature)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
