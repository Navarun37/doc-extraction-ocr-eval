"""
schema_utils.py
---------------
สร้าง JSON Schema Template จาก Ground Truth JSON
ใช้ infer field types อัตโนมัติ (string, date-time, integer, enum, verbatim-string)
"""

import re


def is_date_string(s: str) -> bool:
    s = s.strip()
    patterns = [
        r"\d{4}-\d{2}-\d{2}",
        r"\d{2}/\d{2}/\d{4}",
        r"\d{2}\.\d{2}\.\d{2,4}",
        r"[A-Z]{3,9} \d{1,2}, \d{4}",
        r"\d{1,2} [A-Za-z]{3,9} \d{4}",
    ]
    return any(re.fullmatch(p, s) for p in patterns)


def is_enum_candidate(s: str) -> bool:
    return s.strip().upper() in ("YES", "NO", "MAYBE")


def is_verbatim(s: str) -> bool:
    return bool(re.match(r"^[A-Za-z0-9\-./_ ]+$", s)) and len(s.split()) <= 6


def infer_field_type(value):
    if isinstance(value, bool):
        return "enum"
    elif isinstance(value, int):
        return "integer"
    elif isinstance(value, float):
        return "number"
    elif isinstance(value, str):
        s = value.strip()
        if is_enum_candidate(s):
            return "enum"
        elif is_date_string(s):
            return "date-time"
        elif s.isdigit():
            return "integer"
        elif is_verbatim(s):
            return "verbatim-string"
        else:
            return "string"
    elif isinstance(value, list):
        if not value:
            return ["string"]
        return [infer_field_type(value[0])]
    elif isinstance(value, dict):
        return extract_schema_from_json(value)
    return "string"


def merge_dicts(d1: dict, d2: dict) -> dict:
    if not isinstance(d1, dict) or not isinstance(d2, dict):
        return "string"
    result = {}
    for key in set(d1) | set(d2):
        v1, v2 = d1.get(key), d2.get(key)
        if isinstance(v1, dict) and isinstance(v2, dict):
            result[key] = merge_dicts(v1, v2)
        elif v1 == v2:
            result[key] = v1
        else:
            result[key] = "string"
    return result


def extract_schema_from_json(data):
    """
    สร้าง NuExtract schema template จาก Ground Truth JSON

    ตัวอย่าง:
        {"name": "John", "date": "2023-01-01"}
        → {"name": "string", "date": "date-time"}
    """
    if isinstance(data, dict):
        return {k: extract_schema_from_json(v) for k, v in data.items()}
    elif isinstance(data, list):
        if not data:
            return ["string"]
        schemas = [extract_schema_from_json(item) for item in data]
        result = schemas[0]
        for s in schemas[1:]:
            if isinstance(result, dict) and isinstance(s, dict):
                result = merge_dicts(result, s)
        return [result]
    else:
        return infer_field_type(data)
