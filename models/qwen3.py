from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_qwen3(model_name: str = "Qwen/Qwen3-30B-A3B", *, quantize_4bit: bool = True):
    print(f"[load] {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if quantize_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            quantization_config=bnb,
            low_cpu_mem_usage=True,
        ).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
        ).eval()

    return model, tokenizer


def _input_device(model) -> torch.device:
    """Resolve the device hosting the embedding layer for sharded models."""
    if hasattr(model, "hf_device_map") and isinstance(model.hf_device_map, dict):
        for k in ["model.embed_tokens", "embed_tokens", "transformer.wte"]:
            if k in model.hf_device_map:
                return torch.device(model.hf_device_map[k])
        for _, dev in model.hf_device_map.items():
            if isinstance(dev, str) and dev.startswith("cuda"):
                return torch.device(dev)
    if hasattr(model, "device"):
        return model.device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def complete_text(
    model,
    tokenizer,
    *,
    system_text: str,
    user_text: str,
    max_new_tokens: int = 120,
) -> str:
    """System + user completion (for AI2-Thor planner)."""
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    text_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer([text_prompt], return_tensors="pt", padding=False)
    device = _input_device(model)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=False,
        )

    gen_ids = out_ids[0, input_len:].detach().cpu()
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def complete_text_simple(
    model,
    tokenizer,
    *,
    prompt: str,
    max_new_tokens: int = 16,
) -> str:
    """Prompt-only completion with no system/user split (for MiniGrid planner)."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer([text], return_tensors="pt").to(next(model.parameters()).device)

    with torch.no_grad():
        out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    output_ids = out_ids[0][len(inputs["input_ids"][0]):]
    return tokenizer.decode(output_ids, skip_special_tokens=True).strip()
