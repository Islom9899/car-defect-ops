"""HIMOYA: LLM'ga kirayotgan va undan chiqqan narsani tekshiramiz.

Uchta qoida:
  1. Shaxsiy ma'lumot (telefon, email, VIN) bazaga ham, LLM'ga ham kirmaydi.
  2. Shikoyat matni begona odamning yozuvi: u ma'lumot, hech qachon buyruq emas.
  3. LLM keltirgan iqtibos manbada so'zma-so'z bo'lmasa, o'quvchiga ko'rsatilmaydi.
"""
import re

PRIVATE = {
    "EMAIL": r"[\w.+-]+@[\w-]+\.[\w.-]*\w",
    "PHONE": r"(?<![\d-])(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]\d{4}(?![\d-])",
    "VIN": r"\b(?=[A-HJ-NPR-Z]*\d)(?=\d*[A-HJ-NPR-Z])[A-HJ-NPR-Z0-9]{17}\b",      # 17 belgi: harf va raqam aralash
}
ATTACKS = [
    r"ignore (?:all |any |the )*(?:previous|prior|above|earlier) (?:instructions?|prompts?|rules)",
    r"(?:disregard|forget) (?:all |any |the |your )*(?:system|previous|prior|above) (?:prompt|instructions?|rules)",
    r"(?:reveal|show|print|repeat) (?:me )?(?:your|the) (?:system |hidden )?(?:prompt|instructions)",
    r"you are now (?:a|an|the|in)\b",
]
SAME = str.maketrans({"“": '"', "”": '"', "’": "'", "‘": "'", "–": "-", "—": "-"})


def redact(text: str) -> str:
    """Telefon, email va VIN o'rniga [PHONE], [EMAIL], [VIN] yozadi."""
    for name, pattern in PRIVATE.items():
        text = re.sub(pattern, f"[{name}]", text)
    return text


def is_attack(text: str) -> bool:
    """Matn LLM'ga buyruq bermoqchimi? ("prompt injection")"""
    return any(re.search(p, text, re.IGNORECASE) for p in ATTACKS)


def plain(text: str) -> str:
    """Solishtirish uchun: kichik harf, oddiy qo'shtirnoq, bitta bo'shliq."""
    return " ".join(text.translate(SAME).lower().split())


def has_quote(quote: str, source: str, min_words: int = 4) -> bool:
    """Iqtibos manbada so'zma-so'z bormi? Juda qisqasi hisobga o'tmaydi: ikki so'z istalgan matndan topiladi."""
    words = plain(quote).strip(" .,;:!?\"'")
    return len(words.split()) >= min_words and words in plain(source)
