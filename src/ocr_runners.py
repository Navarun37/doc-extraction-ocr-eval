"""
ocr_runners.py
--------------
OCR runners สำหรับ 3 ระบบ — ทุกตัว return full_text string
ไม่มี hardcoded paths — รับ path ผ่าน argument
"""

import json
import sys
from pathlib import Path


def run_nuextract_ocr(img_path: str, model, processor, process_vision_fn) -> str:
    """OCR ด้วย NuExtract Vision (image → full_text โดยตรง)"""
    import torch

    file_uri = f"file://{Path(img_path).resolve()}"
    messages = [{"role": "user", "content": [{"type": "image", "image": file_uri}]}]
    template = '{"full_text": "string"}'

    text = processor.tokenizer.apply_chat_template(
        messages, template=template, tokenize=False, add_generation_prompt=True
    )
    image_inputs = process_vision_fn(messages)
    inputs = processor(text=[text], images=image_inputs, return_tensors="pt").to(
        next(model.parameters()).device
    )

    with torch.no_grad():
        out_ids = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=2048)
    raw = processor.batch_decode(
        out_ids[:, inputs.input_ids.shape[-1]:], skip_special_tokens=True
    )[0]

    try:
        return json.loads(raw)["full_text"]
    except Exception:
        return raw


def run_google_ocr(img_path: str, google_ocr_fn) -> str:
    """OCR ด้วย Google OCR wrapper — return paragraph_text"""
    _img_plot, _img_result, _lines, _group_words, paragraph_text = google_ocr_fn(img_path)
    return paragraph_text


def run_inhouse_ocr(img_path: str, craft_net, refine_net, rec_model, read_image_fn, inference_fn) -> str:
    """OCR ด้วย In-house CRAFT model — return full_text"""
    image = read_image_fn(img_path)
    json_output, _ = inference_fn(
        image, craft_net=craft_net, refine_net=refine_net,
        rec_model=rec_model, padd=5, long_size=800,
    )
    try:
        return json_output["responses"]["pages"][0]["fullText"]["text"]
    except (KeyError, IndexError):
        return ""


def get_google_ocr_fn():
    """Import Google OCR inference function"""
    try:
        from google_ocr import inference
        return inference
    except ImportError:
        raise ImportError(
            "ไม่พบ google_ocr module\n"
            "ตรวจสอบว่า google_ocr.py อยู่ใน PYTHONPATH"
        )


def get_inhouse_ocr_fns(inhouse_path: str):
    """Import In-house OCR functions + load models"""
    if not inhouse_path:
        raise ValueError(
            "ต้องกำหนด inhouse_ocr_path ใน config หรือ env var INHOUSE_OCR_PATH"
        )
    sys.path.insert(0, inhouse_path)
    try:
        import inhourse
        from inhourse import load_craftnet_model, load_refinenet_model, read_image
        from Inhouse_ocr.inhourse import inference

        craft_net  = load_craftnet_model()
        refine_net = load_refinenet_model()
        return inference, read_image, craft_net, refine_net
    except ImportError as e:
        raise ImportError(f"ไม่สามารถโหลด In-house OCR: {e}")
