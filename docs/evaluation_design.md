# 📐 Evaluation Design

## Summary Table

| Task | OCR Input | Schema Source | วัตถุประสงค์ |
|------|-----------|--------------|------------|
| 1.1 | NuExtract Vision | Inferred จาก GT | Baseline — model เห็นภาพโดยตรง |
| 1.1 | Google OCR → text | Inferred จาก GT | OCR accuracy สูง |
| 1.1 | In-house OCR → text | Inferred จาก GT | Custom offline OCR |
| 1.2 | ทุก OCR | Fixed จาก GT | วัด OCR sensitivity |

---

## Metrics

**Levenshtein Similarity**
```python
sim = Levenshtein.ratio(predicted_value, gt_value)
# match ถ้า sim ≥ threshold (default 0.90)
```

| Threshold | ผล |
|-----------|-----|
| 0.85 | Lenient |
| **0.90** | **Balanced (default)** |
| 0.95 | Strict |

**Macro F1** — เฉลี่ยต่อ document  
**Micro F1** — รวม TP/FP/FN ทุก field ทุก document

---

## Schema Inference Types

| Value ตัวอย่าง | Type ที่ infer |
|--------------|--------------|
| `"John Smith"` | `"string"` |
| `"2023-01-01"` | `"date-time"` |
| `"YES"` / `"NO"` | `"enum"` |
| `"AB-1234"` | `"verbatim-string"` |
| `42` | `"integer"` |
| `3.14` | `"number"` |
