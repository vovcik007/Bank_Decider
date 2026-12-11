# Bank Decider

A Ukrainian-language decision model (`choice`, `score`, `noul`) for banking customer support with **zero generated tokens** (`output_tokens = 0`) and a `POST /v1/systemone` API.

- **Model & Adapter Weights (Hugging Face):** [vovcik007/bank-decider](https://huggingface.co/vovcik007/bank-decider)
- **Dataset (Hugging Face):** [vovcik007/bank-decider-dataset](https://huggingface.co/datasets/vovcik007/bank-decider-dataset) *(partially synthetic, partially translated from BANKING77, and partially human-authored Ukrainian challenge examples)*
- **Repository (GitHub):** [vovcik007/Bank_Decider](https://github.com/vovcik007/Bank_Decider)

---

## Architecture

1. **Backbone:** **`Qwen3.5`** (`0.8B` or `2B`, text `language_model` only; LM generation head and vision tower are unused).
2. **Pointer Head** (`query` and `option` linear projections in [`decider.py`](decider.py)): in a single forward pass, computes dot-product logits between the decision query position and each candidate option position, then applies `softmax(logits / T)` with a calibrated temperature `T`.
3. **`POST /v1/systemone`** ([`systemone_api/`](systemone_api/)):
   - `choice` → returns `choice`, `probabilities`, and `confidence`;
   - `score` → maps the `criteria` array to `0..K-1` indices and returns expected score `Σ(i × P(i))`, `probabilities`, `legend`, and `confidence`;
   - `noul` → evaluates `"Так"` / `"Ні"` (`true` / `false`) and returns `noul = P("true")`;
   - Strict schema validation and output formatting enforced via Pydantic discriminated unions (`output_tokens == 0`, `422` validation errors on invalid requests).

---

## Repository Structure

```text
├── notebooks/
│   ├── Bank_Decider_0.8B.ipynb             # Two-stage training for Qwen3.5-0.8B (head -> QLoRA)
│   ├── Bank_Decider_2B.ipynb               # Two-stage training for Qwen3.5-2B (head -> QLoRA)
│   ├── Bank_Decider_Evaluation.ipynb       # Checkpoint evaluation, NLL/Brier/ECE/MAE & T fitting
│   └── Bank_Decider_SystemOne_Kaggle.ipynb # Live POST /v1/systemone API demo on Kaggle
├── reports/
│   ├── calibration_report.md               # Detailed calibration report + reliability bin tables
│   ├── reliability_test.png                # Before/after reliability diagram on test
│   ├── live_api_demo_results.json          # Live /v1/systemone outputs captured on Kaggle
│   ├── best_by_size.csv                    # Per-task and per-split metrics for selected models
│   └── selected_by_validation.csv          # Checkpoints selected by raw validation NLL
├── systemone_api/                          # FastAPI server for POST /v1/systemone & pytest suite
├── decider.py                              # Decider model, DecisionCollator, checkpoint loader
├── predict.py                              # Interactive CLI utility (auto-downloads from HF Hub)
├── example_request.json                    # Sample JSON request for CLI inference
└── requirements.txt                        # Minimal dependencies for inference and API
```

---

## Quantitative Results

Evaluated on fixed splits (**902** test decisions and **24** original Ukrainian `challenge_uk` requests). Temperature `T` is fitted on a held-out calibration subset of `validation` by minimizing NLL. In all modes, `generated_tokens = 0`.

### Overall Comparison (Test & Challenge)

| Model / Checkpoint | Peak VRAM (train) | Split | Mode | T | Accuracy | NLL ↓ | Brier ↓ | ECE ↓ | Score MAE ↓ |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-2B/head` (head-only) | 3.69 GiB | `test` (902) | raw | 1.00 | 0.6386 | 1.0744 | 0.5093 | 0.1128 | 0.6204 |
| `Qwen3.5-2B/head` (head-only) | 3.69 GiB | `test` (902) | calibrated | 1.26 | 0.6386 | 1.0103 | 0.4976 | 0.0773 | 0.6235 |
| `Qwen3.5-0.8B/r32_a16` | 2.03 GiB | `test` (902) | raw | 1.00 | 0.7894 | 2.3013 | 0.3872 | 0.1760 | 0.6668 |
| `Qwen3.5-0.8B/r32_a16` | 2.03 GiB | `test` (902) | **calibrated** | **2.37** | **0.7894** | **1.0948** | **0.3744** | **0.1397** | **0.6662** |
| `Qwen3.5-2B/r2_a4` (best) | 4.37 GiB | `test` (902) | raw | 1.00 | 0.8060 | 2.1960 | 0.3580 | 0.1665 | 0.5831 |
| **`Qwen3.5-2B/r2_a4` (best)** | **4.37 GiB** | **`test` (902)** | **calibrated** | **2.82** | **0.8060** | **0.8909** | **0.3281** | **0.1197** | **0.5819** |
| `Qwen3.5-0.8B/r32_a16` | 2.03 GiB | `challenge_uk` (24) | calibrated | 2.37 | 0.4583 | 1.4489 | 0.5588 | 0.2144 | — |
| **`Qwen3.5-2B/r2_a4`** | **4.37 GiB** | **`challenge_uk` (24)** | **calibrated** | **2.82** | **0.6250** | **1.2406** | **0.5324** | **0.1610** | — |

### Per-Task Breakdown on `test` (Calibrated)

| Task (type) | N | `0.8B/r32_a16` Acc / NLL | `2B/r2_a4` Acc / NLL |
|---|---:|---:|---:|
| `route` (`choice`, 4–12 options) | 480 | **0.8813** / 0.4686 | 0.8625 / **0.3773** |
| `frustration` (`score`, 0..2) | 366 | 0.6667 / 2.0372 (MAE 0.6662) | **0.7104** / **1.6678** (MAE **0.5819**) |
| `explicit_refund` (`noul`) | 28 | 0.6429 / 0.4851 | **0.9286** / 0.2244 |
| `unknown_operation` (`noul`) | 28 | 0.9643 / 0.1209 | 0.9643 / 0.2085 |

![Reliability diagram on test](reports/reliability_test.png)

Full reliability bin tables (10 bins) before and after calibration are available in [`reports/calibration_report.md`](reports/calibration_report.md).

---

## Qualitative Analysis

1. **Impact of LoRA & Model Scale:** Adapting the Qwen3.5 backbone (`head → QLoRA`) boosted test accuracy from `63.9%` (`head-only`) to `80.6%` (`2B r2_a4`). On the harder `challenge_uk` split (`62.5%` vs `45.8%`) and `explicit_refund` (`92.9%` vs `64.3%`), `2B` generalizes significantly better than `0.8B`.
2. **Calibration Behavior:** Without temperature scaling, LoRA models are overconfident (~90% of test predictions fall in the `[0.9, 1.0)` bin at ~83% actual accuracy). Temperature scaling substantially lowers NLL and ECE on `test` and `challenge_uk`. However, on small binary subtasks (`unknown_operation`, `explicit_refund` for `2B`, `n=28`) where raw NLL was already very low, a single global `T > 2` over-smooths probabilities and slightly worsens local NLL/ECE (documented in the calibration report).
3. **Live `POST /v1/systemone` Run (`0.8B/r32_a16`, [`reports/live_api_demo_results.json`](reports/live_api_demo_results.json)):**
   - **Zero-shot `choice` & option permutation invariance:** Accurately selected `billing` (`0.894`) on the homework specification example and `unauthorized_tx` (`0.874`) on unseen keys. Permuting option order for `route_custom` preserved the `payment_tracking` choice with nearly identical probability (`0.99743` vs `0.99739`).
   - **Limitations of `0.8B` on `noul` and `frustration`:** On unseen phrasings, `0.8B` shows lower confidence on `wants_refund` (`0.466`) and underestimates `frustration` when synthetic training style markers are absent — matching its lower test accuracy on `explicit_refund` (`0.643`) and `frustration` (`0.667`). Use `qwen3.5-2b-r2-a4` for higher accuracy.
   - **API Contract:** Invalid requests (empty `criteria` `{}` / `[]`, unknown `type: "ranking"`) all returned `422` validation errors, while all valid requests returned schema-compliant JSON with `output_tokens == 0`.

---

## Hardware Requirements

| Runtime | Minimum / Recommended Hardware | Notes |
|---|---|---|
| **GPU (Windows / Linux)** — recommended | NVIDIA GPU with **4–6 GB VRAM** (`0.8B` ~2 GB, `2B` ~4.4 GB in NF4), **8+ GB RAM** | Optionally install `bitsandbytes==0.49.2` for 4-bit NF4, or run in FP16/BF16 |
| **macOS (Apple Silicon M1/M2/M3/M4)** | **8–16+ GB Unified Memory** | `predict.py` automatically uses `mps` in FP16 without `bitsandbytes` |
| **CPU (Windows / macOS / Linux)** | **8–16 GB RAM**, multi-core CPU | Runs in FP32 (`0.8B` ~3–4 GB RAM, `2B` ~8–10 GB RAM; slower inference) |
| **No local GPU (Kaggle)** | Free **Kaggle GPU T4 (16 GB)** | Run [`notebooks/Bank_Decider_SystemOne_Kaggle.ipynb`](notebooks/Bank_Decider_SystemOne_Kaggle.ipynb) |

---

## Step-by-Step Console Usage

`predict.py` automatically downloads the adapter and pointer head from [vovcik007/bank-decider](https://huggingface.co/vovcik007/bank-decider) on Hugging Face (the base `Qwen/Qwen3.5-*` backbone is downloaded automatically on first run).

### Windows (PowerShell)

```powershell
git clone https://github.com/vovcik007/Bank_Decider.git
cd Bank_Decider

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Optional (NVIDIA GPU 4-bit NF4):
# pip install bitsandbytes==0.49.2

# 1) Interactive console mode (defaults to 2B model):
python predict.py

# Or the lighter 0.8B model (faster on CPU / smaller GPUs):
python predict.py --variant qwen3.5-0.8b-r32-a16

# 2) Classify a JSON request file:
python predict.py vovcik007/bank-decider example_request.json
```

### macOS & Linux (Terminal / bash / zsh)

```bash
git clone https://github.com/vovcik007/Bank_Decider.git
cd Bank_Decider

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional (Linux NVIDIA GPU 4-bit NF4 only):
# pip install bitsandbytes==0.49.2

# 1) Interactive console mode:
python predict.py

# Or the lighter 0.8B model (recommended for 8 GB Mac / CPU):
python predict.py --variant qwen3.5-0.8b-r32-a16

# 2) Classify a JSON request file:
python predict.py vovcik007/bank-decider example_request.json
```

In interactive mode, type the customer message, question, and options as `key: description` (or press `Enter` immediately for binary `Так`/`Ні`), and the CLI prints the predicted key, option probabilities, and confidence.

### Running the `POST /v1/systemone` HTTP API

```bash
# Linux / macOS:
export DECIDER_CHECKPOINT="vovcik007/bank-decider"
export DECIDER_VARIANT="qwen3.5-2b-r2-a4"
uvicorn app:app --app-dir systemone_api --host 127.0.0.1 --port 8000
```

```powershell
# Windows PowerShell:
$env:DECIDER_CHECKPOINT = "vovcik007/bank-decider"
$env:DECIDER_VARIANT = "qwen3.5-2b-r2-a4"
uvicorn app:app --app-dir systemone_api --host 127.0.0.1 --port 8000
```

Run API contract tests (uses a deterministic mock scorer, no large weights needed):
```bash
pytest systemone_api/tests/test_systemone.py -v
```
