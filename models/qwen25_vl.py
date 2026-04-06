from __future__ import annotations

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq


def load_qwen25_vl(model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
    print(f"[load] {model_name}")
    model = AutoModelForVision2Seq.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    return model, processor


def generate_mm(
    model,
    processor,
    *,
    user_text: str,
    pil_img: Image.Image,
    max_new_tokens: int = 160,
) -> str:
    """Multimodal generation: image + text."""
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
    ]
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text_prompt],
        images=[pil_img.convert("RGB")],
        return_tensors="pt",
        padding=False,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.inference_mode():
        out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    trimmed = [o[len(i):] for i, o in zip(inputs["input_ids"], out_ids)]
    decoded = processor.batch_decode(trimmed, skip_special_tokens=True)
    return decoded[0].strip()


def generate_text(
    model,
    processor,
    *,
    system_text: str = "",
    user_text: str,
    max_new_tokens: int = 64,
) -> str:
    """Text-only generation using the VLM as a language model."""
    messages = []
    if system_text:
        messages.append({"role": "system", "content": [{"type": "text", "text": system_text}]})
    messages.append({"role": "user", "content": [{"type": "text", "text": user_text}]})
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text_prompt], return_tensors="pt", padding=False)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.inference_mode():
        out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    trimmed = [o[len(i):] for i, o in zip(inputs["input_ids"], out_ids)]
    decoded = processor.batch_decode(trimmed, skip_special_tokens=True)
    return decoded[0].strip()
