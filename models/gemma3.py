from __future__ import annotations

import torch
from PIL import Image
from transformers import AutoProcessor, Gemma3ForConditionalGeneration


def load_gemma3(model_name: str, *, dtype: str = "bfloat16"):
    print(f"[load] {model_name}")
    torch_dtype = torch.float16 if dtype == "float16" else torch.bfloat16
    model = Gemma3ForConditionalGeneration.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch_dtype,
    ).eval()
    processor = AutoProcessor.from_pretrained(model_name)
    return model, processor


def generate_mm(
    model,
    processor,
    *,
    user_text: str,
    pil_img: Image.Image,
    max_new_tokens: int = 256,
    do_sample: bool = False,
) -> str:
    """Multimodal generation: image + text."""
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": user_text}],
        }
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[prompt],
        images=[pil_img.convert("RGB")],
        return_tensors="pt",
        padding=False,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            do_sample=do_sample,
            max_new_tokens=max_new_tokens,
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.eos_token_id,
        )

    prompt_len = inputs["input_ids"].shape[-1]
    gen_ids = out_ids[0, prompt_len:]
    return processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def generate_text(
    model,
    processor,
    *,
    system_text: str,
    user_text: str,
    max_new_tokens: int = 128,
) -> str:
    """Text-only generation with system + user messages."""
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_text}]},
        {"role": "user", "content": [{"type": "text", "text": user_text}]},
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    input_len = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.eos_token_id,
        )

    gen = out[0][input_len:]
    return processor.decode(gen, skip_special_tokens=True).strip()
