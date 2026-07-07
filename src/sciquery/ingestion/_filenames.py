from __future__ import annotations


def safe_filename(value: str, *, default: str = "paper") -> str:
    cleaned = "".join(char if char.isalnum() or char in ".-_" else "_" for char in value)
    return cleaned.strip("_") or default
