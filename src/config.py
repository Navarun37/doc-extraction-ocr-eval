"""
config.py
---------
Central configuration — paths, model, thresholds
ปรับ paths ผ่าน environment variables หรือ argument ใน pipeline.py
"""

import os
from dataclasses import dataclass, field


@dataclass
class Config:
    # ── Model ─────────────────────────────────────────────────────────────────
    # "numind/NuExtract-2.0-8B"  ← ปรับถ้า VRAM พอ (ต้องการ ~20GB)
    model_name: str = "numind/NuExtract-2.0-2B"
    torch_dtype: str = "bfloat16"

    # ── Data paths ────────────────────────────────────────────────────────────
    # ค่า default ชี้ไปยังโฟลเดอร์ data/ ใน repo
    # override ได้ผ่าน environment variable:
    #   export DOC_ROOT=/your/custom/path
    root_img:   str = os.environ.get("DOC_ROOT", "data") + "/pre_image"
    root_gt:    str = os.environ.get("DOC_ROOT", "data") + "/pre_label"
    output_dir: str = os.environ.get("DOC_ROOT", "data") + "/outputs"

    # Document type folders
    name_list: list = field(default_factory=lambda: [
        "entity_list", "kv", "kv_nested", "multilingual", "relation"
    ])

    # ── Evaluation ────────────────────────────────────────────────────────────
    threshold: float = 0.90   # Levenshtein similarity threshold

    # ── Generation ────────────────────────────────────────────────────────────
    max_new_tokens: int = 2048
    do_sample: bool     = False
    num_beams: int      = 1

    # ── In-house OCR (optional) ───────────────────────────────────────────────
    # ตั้งค่าเมื่อใช้ In-house OCR เท่านั้น
    inhouse_ocr_path: str = os.environ.get("INHOUSE_OCR_PATH", "")
    font_family: str      = os.environ.get("THAI_FONT_PATH", "")


cfg = Config()
