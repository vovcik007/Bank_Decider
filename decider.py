"""Qwen text backbone + a shared pointer head, with no LM vocabulary head."""
import json
import math
from pathlib import Path

import torch
from torch import nn
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration


def load_backbone(model_id, revision, dtype, *, qlora=False, device=None, dequantize=False):
    # Let Transformers map the official checkpoint keys, then retain only text.
    options = {}
    if qlora:
        if device is None:
            raise ValueError("QLoRA needs an explicit device for the quantized backbone.")
        options["device_map"] = {"": str(device)}
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
            llm_int8_skip_modules=["lm_head", "visual"],
        )
    pretrained = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_id, revision=revision, dtype=dtype, attn_implementation="sdpa", **options
    )
    if dequantize:
        pretrained.dequantize()
    backbone = pretrained.model.language_model
    del pretrained
    backbone.config.use_cache = False
    if qlora and not dequantize:
        # PEFT receives the text submodule, so retain the flag it uses to wrap
        # bitsandbytes Linear4bit layers correctly.
        backbone.is_loaded_in_4bit = True
        backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=False)
    return backbone


class Decider(nn.Module):
    def __init__(self, backbone, width=128):
        super().__init__()
        self.backbone = backbone
        self.query = nn.Linear(backbone.config.hidden_size, width, bias=False)
        self.option = nn.Linear(backbone.config.hidden_size, width, bias=False)

    def forward(self, input_ids, attention_mask, option_pos, query_pos):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                               use_cache=False).last_hidden_state
        row = torch.arange(hidden.shape[0], device=hidden.device)
        query = self.query(hidden[row, query_pos].float())
        options = self.option(hidden[row[:, None], option_pos.clamp_min(0)].float())
        logits = (query[:, None].float() * options.float()).sum(dim=-1) / math.sqrt(query.shape[-1])
        return logits.masked_fill(option_pos < 0, -10000.0)


class DecisionCollator:
    def __init__(self, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad = tokenizer.pad_token_id
        if self.pad is None or tokenizer.eos_token_id is None:
            raise ValueError("This tokenizer needs both pad_token_id and eos_token_id.")
        self.marker = [tokenizer.eos_token_id]

    def tokens(self, text, limit=None):
        return self.tokenizer.encode(text, add_special_tokens=False)[:limit]

    def encode(self, row):
        # Input order matters for a causal model: the final query marker sees
        # the message and all descriptions. Candidate keys stay outside the model.
        question = self.tokens("Критерій: " + row["question"] + "\n", 72)
        tail = list(question)
        positions = []
        for option in row["options"]:
            tail += self.tokens("\n- " + option["description"], 48)
            tail += self.marker
            positions.append(len(tail) - 1)
        tail += self.tokens("\nРішення") + self.marker
        prefix = self.tokens("Звернення:\n")
        room = self.max_length - len(prefix) - len(tail)
        if room < 16:
            raise ValueError("Option descriptions are too long for this context limit.")
        prefix += self.tokens(row["state"], room)
        return prefix + tail, [len(prefix) + position for position in positions]

    def __call__(self, rows):
        encoded = [self.encode(row) for row in rows]
        tokens = max(len(ids) for ids, _ in encoded)
        options = max(len(positions) for _, positions in encoded)
        batch = {"input_ids": [], "attention_mask": [], "option_pos": [], "query_pos": []}
        for ids, positions in encoded:
            pad = tokens - len(ids)
            batch["input_ids"].append(ids + [self.pad] * pad)
            batch["attention_mask"].append([1] * len(ids) + [0] * pad)
            batch["option_pos"].append(positions + [-1] * (options - len(positions)))
            batch["query_pos"].append(len(ids) - 1)
        return {key: torch.tensor(value) for key, value in batch.items()}


def make_model(model_id, revision, dtype, tune_backbone, *, qlora=False, device=None, rank=16, alpha=32):
    backbone = load_backbone(model_id, revision, dtype, qlora=qlora, device=device)
    backbone.requires_grad_(False)
    if tune_backbone:
        config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.05,
                            target_modules=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"])
        backbone = get_peft_model(backbone, config)
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return place_model(Decider(backbone), device, qlora)


def place_model(model, device, quantized):
    if device is not None:
        if quantized:
            # Transformers already placed the 4-bit backbone. Move only the new head.
            model.query.to(device)
            model.option.to(device)
        else:
            model.to(device)
    return model


def save_model(model, tokenizer, path, metadata):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if metadata["lora"]:
        model.backbone.save_pretrained(path / "adapter")
    torch.save({"query": model.query.state_dict(), "option": model.option.state_dict()}, path / "head.pt")
    tokenizer.save_pretrained(path / "tokenizer")
    (path / "model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def restore_head(model, path):
    weights = torch.load(Path(path) / "head.pt", map_location="cpu", weights_only=True)
    model.query.load_state_dict(weights["query"])
    model.option.load_state_dict(weights["option"])


def load_model(path, device, dtype, *, dequantize=False, quantized=None):
    path = Path(path)
    meta = json.loads((path / "model.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer", local_files_only=True)
    is_nf4 = meta.get("quantization") == "nf4"
    if quantized is None:
        quantized = is_nf4 and (device.type == "cuda" or dequantize)
    if dequantize and not is_nf4:
        raise ValueError("Dequantization requires an NF4 checkpoint.")
    backbone = load_backbone(meta["base_model"], meta["revision"], dtype, qlora=quantized,
                             device=device, dequantize=dequantize)
    if meta["lora"]:
        backbone = PeftModel.from_pretrained(backbone, path / "adapter")
    model = Decider(backbone)
    restore_head(model, path)
    model = place_model(model, device, quantized).eval()
    return model, DecisionCollator(tokenizer, meta["max_length"]), meta
