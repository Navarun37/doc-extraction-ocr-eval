"""
extractor.py
------------
Template-guided structured extraction ด้วย NuExtract-2.0
"""

import json

import torch
from PIL import Image


def extract_from_image(img_path, schema, model, processor, process_vision_fn, max_new_tokens=2048):
    """Extract structured data จากภาพโดยตรง (NuExtract Vision mode)"""
    template = json.dumps(schema, ensure_ascii=False, indent=2)
    image    = Image.open(img_path).convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image", "image": image}]}]

    text = processor.tokenizer.apply_chat_template(
        messages, template=template, tokenize=False, add_generation_prompt=True
    )
    image_inputs = process_vision_fn(messages)
    inputs = processor(
        text=[text], images=image_inputs, padding=True, return_tensors="pt"
    ).to(next(model.parameters()).device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens
        )
    trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
    raw = processor.batch_decode(trimmed, skip_special_tokens=True)[0]

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        print(f"  ⚠️  JSON parse error: {img_path}")
        return None


def extract_from_text(full_text, schema, model, processor, max_new_tokens=2048):
    """Extract structured data จาก full_text string (OCR output)"""
    template = json.dumps(schema, ensure_ascii=False, indent=2)
    messages = [{"role": "user", "content": full_text}]

    text = processor.tokenizer.apply_chat_template(
        messages, template=template, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text], padding=True, return_tensors="pt"
    ).to(next(model.parameters()).device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens
        )
    trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
    raw = processor.batch_decode(trimmed, skip_special_tokens=True)[0]

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        print("  ⚠️  JSON parse error (text input)")
        return None
