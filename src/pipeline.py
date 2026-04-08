"""
pipeline.py
-----------
Entry point — Task 1.1 OCR Comparison / Task 1.2 Schema-Controlled

Usage:
    python src/pipeline.py --task 1.1 --ocr nuextract
    python src/pipeline.py --task 1.1 --ocr google
    python src/pipeline.py --task 1.1 --ocr inhouse
    python src/pipeline.py --task 1.2
    python src/pipeline.py --task all --ocr nuextract

Environment variables (optional):
    DOC_ROOT          = path to data folder (default: ./data)
    INHOUSE_OCR_PATH  = path to In-house OCR module
    THAI_FONT_PATH    = path to Thai font file
"""

import argparse
import json
import logging
import os

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def run_task_1_1(cfg, ocr_type: str) -> None:
    """Task 1.1: เปรียบเทียบ OCR 3 ระบบ"""
    from model_loader import load_model, process_all_vision_info
    from schema_utils import extract_schema_from_json
    from extractor import extract_from_image, extract_from_text
    from evaluate import evaluate_folder, make_report

    model, processor = load_model(cfg.model_name)
    report = []

    for folder in cfg.name_list:
        img_dir = os.path.join(cfg.root_img, folder)
        gt_dir  = os.path.join(cfg.root_gt,  folder)

        if not (os.path.isdir(img_dir) and os.path.isdir(gt_dir)):
            logger.warning(f"Skip {folder}: directory not found")
            continue

        img_files = [f for f in os.listdir(img_dir)
                     if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        logger.info(f"[{folder}] {len(img_files)} images | OCR: {ocr_type}")

        predictions = {}
        for img_name in sorted(img_files):
            img_path = os.path.join(img_dir, img_name)
            gt_path  = os.path.join(gt_dir,  img_name.replace(".png", ".json"))
            if not os.path.exists(gt_path):
                continue

            with open(gt_path, "r", encoding="utf-8") as f:
                gt = json.load(f)
            schema = extract_schema_from_json(gt)

            if ocr_type == "nuextract":
                pred = extract_from_image(img_path, schema, model, processor, process_all_vision_info)

            elif ocr_type == "google":
                from ocr_runners import get_google_ocr_fn, run_google_ocr
                full_text = run_google_ocr(img_path, get_google_ocr_fn())
                pred = extract_from_text(full_text, schema, model, processor)

            elif ocr_type == "inhouse":
                from ocr_runners import get_inhouse_ocr_fns, run_inhouse_ocr
                infer_fn, read_fn, craft, refine = get_inhouse_ocr_fns(cfg.inhouse_ocr_path)
                full_text = run_inhouse_ocr(img_path, craft, refine, None, read_fn, infer_fn)
                pred = extract_from_text(full_text, schema, model, processor)

            else:
                raise ValueError(f"Unknown OCR type: {ocr_type}")

            if pred is not None:
                predictions[img_name] = pred

        metrics = evaluate_folder(folder, predictions, gt_dir, cfg.threshold)
        if metrics:
            report.append(list(metrics.values()))

    out_dir = os.path.join("outputs", ocr_type)
    os.makedirs(out_dir, exist_ok=True)
    make_report(report, output_dir=out_dir)
    logger.info(f"✅ Task 1.1 [{ocr_type}] complete → {out_dir}")


def run_task_1_2(cfg) -> None:
    """Task 1.2: Schema-Controlled — คง schema จาก GT เปลี่ยนเฉพาะ OCR"""
    logger.info("Task 1.2: Schema-Controlled Evaluation")
    for ocr_type in ["nuextract", "google"]:
        logger.info(f"  OCR: {ocr_type}")
        run_task_1_1(cfg, ocr_type)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Document Extraction OCR Eval")
    parser.add_argument("--task", choices=["1.1", "1.2", "all"], default="1.1")
    parser.add_argument("--ocr",  choices=["nuextract", "google", "inhouse"],
                        default="nuextract")
    parser.add_argument("--root-img", default=None, help="Override data/pre_image path")
    parser.add_argument("--root-gt",  default=None, help="Override data/pre_label path")
    args = parser.parse_args()

    from config import cfg
    if args.root_img:
        cfg.root_img = args.root_img
    if args.root_gt:
        cfg.root_gt = args.root_gt

    if args.task == "1.1":
        run_task_1_1(cfg, args.ocr)
    elif args.task == "1.2":
        run_task_1_2(cfg)
    elif args.task == "all":
        for ocr in ["nuextract", "google", "inhouse"]:
            run_task_1_1(cfg, ocr)
