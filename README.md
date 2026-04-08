# 📄 Document Information Extraction — OCR Comparison & NuExtract Evaluation

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/NuExtract--2.0-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Research](https://img.shields.io/badge/Type-Applied%20Research-blueviolet?style=for-the-badge)

**เปรียบเทียบ OCR 3 ระบบ + ประเมินคุณภาพ Structured Information Extraction**  
ด้วย NuExtract-2.0 Vision-Language Model และ Levenshtein / Precision / Recall / F1

</div>

---

## 📌 About

โปรเจกต์นี้เปรียบเทียบและประเมินระบบ **Document Information Extraction** โดยวัดว่า OCR แต่ละระบบส่งผลต่อคุณภาพของ structured schema ที่ extract ได้อย่างไร

### OCR Systems Compared

| ระบบ | วิธี |
|------|------|
| **NuExtract OCR** | Vision-Language Model โดยตรง (NuExtract-2.0-2B) |
| **Google OCR** | Google Vision API (in-house wrapper) |
| **In-house OCR** | CRAFT + recognition model |

### Document Types (5 categories)

`entity_list` · `kv` · `kv_nested` · `multilingual` · `relation`

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/Navarun37/doc-extraction-ocr-eval.git
cd doc-extraction-ocr-eval
pip install -r requirements.txt
```

### 2. วางข้อมูล
```
data/
├── pre_image/
│   ├── entity_list/   ← ภาพ .png
│   ├── kv/
│   └── ...
└── pre_label/
    ├── entity_list/   ← Ground Truth .json
    └── ...
```

### 3. รัน
```bash
# Task 1.1: เปรียบเทียบ OCR
python src/pipeline.py --task 1.1 --ocr nuextract
python src/pipeline.py --task 1.1 --ocr google

# Task 1.2: Schema-controlled evaluation
python src/pipeline.py --task 1.2

# Custom data path
python src/pipeline.py --task 1.1 --ocr nuextract \
    --root-img /path/to/images \
    --root-gt  /path/to/labels
```

### Environment Variables (optional)
```bash
export DOC_ROOT=/path/to/data          # override data folder
export INHOUSE_OCR_PATH=/path/to/ocr  # required for --ocr inhouse
export THAI_FONT_PATH=/path/to/font   # optional Thai font
```

---

## 📁 Project Structure

```
doc-extraction-ocr-eval/
├── notebooks/
│   ├── task1_1_ocr_comparison.ipynb
│   └── eval_test.ipynb
├── src/
│   ├── config.py        ← model name, paths (via env vars), thresholds
│   ├── schema_utils.py  ← extract_schema_from_json + infer_field_type
│   ├── model_loader.py  ← NuExtract singleton loader
│   ├── ocr_runners.py   ← run_nuextract / run_google / run_inhouse
│   ├── extractor.py     ← extract_from_image / extract_from_text
│   ├── evaluate.py      ← Levenshtein + P/R/F1 Macro/Micro + charts
│   └── pipeline.py      ← entry point
├── data/                ← วางข้อมูลที่นี่ (ไม่ commit)
├── outputs/             ← CSV reports + charts
├── docs/
│   └── evaluation_design.md
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 📐 Evaluation Metrics

| Metric | คำอธิบาย |
|--------|---------|
| Levenshtein ≥ 0.90 | fuzzy match ระหว่าง predicted value กับ GT |
| Macro F1 | เฉลี่ย F1 ต่อ document |
| Micro F1 | รวม TP/FP/FN ทุก field ทุก document |

---

## ✨ Portfolio Highlights

- 🤖 **NuExtract-2.0** — Vision-Language Model สำหรับ structured document extraction
- 🔁 **3-way OCR Comparison** — NuExtract, Google OCR, In-house CRAFT
- 📐 **Auto Schema Inference** — `extract_schema_from_json()` derive template จาก GT อัตโนมัติ
- 🌐 **Multilingual** — รองรับเอกสารภาษาไทย + อังกฤษ
- 🏭 **Production-oriented** — paths ผ่าน env vars, ไม่มี hardcoded paths

---

## 📬 Contact

**Pavarun (Navarun37)**  
🐙 [@Navarun37](https://github.com/Navarun37)
