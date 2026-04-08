"""
model_loader.py
---------------
โหลด NuExtract-2.0 model + processor (singleton)
"""

import warnings

import torch
from transformers import AutoModelForVision2Seq, AutoProcessor

warnings.filterwarnings("ignore", category=UserWarning)

_model = None
_processor = None


def load_model(model_name: str = "numind/NuExtract-2.0-2B"):
    """โหลด NuExtract model + processor (โหลดแค่ครั้งเดียว)"""
    global _model, _processor
    if _model is not None:
        return _model, _processor

    print(f"Loading {model_name}...")
    _model = AutoModelForVision2Seq.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    _processor = AutoProcessor.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="left",
        use_fast=True,
    )
    _model.eval()
    print(f"✅ Loaded: {_model.config._name_or_path}")
    return _model, _processor


def process_all_vision_info(messages, examples=None):
    """Process vision info จาก messages (batch-aware)"""
    from qwen_vl_utils import fetch_image, process_vision_info

    def get_example_images(ex):
        if not ex:
            return []
        items = ex if isinstance(ex, list) else [ex]
        return [
            fetch_image(e["input"])
            for e in items
            if isinstance(e.get("input"), dict) and e["input"].get("type") == "image"
        ]

    is_batch = messages and isinstance(messages[0], list)
    msgs_batch = messages if is_batch else [messages]
    ex_batch = (
        examples if (examples and isinstance(examples, list) and
                     (isinstance(examples[0], list) or examples[0] is None))
        else ([examples] if examples is not None else None)
    )

    all_images = []
    for i, msgs in enumerate(msgs_batch):
        ex = ex_batch[i] if ex_batch else None
        all_images.extend(get_example_images(ex))
        msg_images, _ = process_vision_info(msgs)
        if msg_images:
            all_images.extend(msg_images)

    return all_images if all_images else None
