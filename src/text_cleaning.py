# src/text_cleaning.py
import re

def clean_text(text: str) -> str:
    """Nettoyage simple pour les transcriptions d'appels."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = text.replace("[pii]", " ")
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
