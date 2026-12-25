"""GUARD: checks what goes into the LLM and what comes out of it.

Three rules:
  1. Personal data (phone, e-mail, VIN) goes neither into the database nor to the LLM.
  2. A complaint is written by a stranger: it is data, never an instruction.
  3. A quote that is not in the source word for word is not shown to the reader.
"""
import re

PRIVATE = {
    "EMAIL": r"[\w.+-]+@[\w-]+\.[\w.-]*\w",
    "PHONE": r"(?<![\d-])(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]\d{4}(?![\d-])",
    "VIN": r"\b(?=[A-HJ-NPR-Z]*\d)(?=\d*[A-HJ-NPR-Z])[A-HJ-NPR-Z0-9]{17}\b",      # 17 letters and digits
}
ATTACKS = [
    r"ignore (?:all |any |the )*(?:previous|prior|above|earlier) (?:instructions?|prompts?|rules)",
    r"(?:disregard|forget) (?:all |any |the |your )*(?:system|previous|prior|above) (?:prompt|instructions?|rules)",
    r"(?:reveal|show|print|repeat) (?:me )?(?:your|the) (?:system |hidden )?(?:prompt|instructions)",
    r"you are now (?:a|an|the|in)\b",
]
SAME = str.maketrans({"“": '"', "”": '"', "’": "'", "‘": "'", "–": "-", "—": "-"})


def redact(text: str) -> str:
    """Replaces phone numbers, e-mails and VINs with [PHONE], [EMAIL], [VIN]."""
    for name, pattern in PRIVATE.items():
        text = re.sub(pattern, f"[{name}]", text)
    return text


def is_attack(text: str) -> bool:
    """Is this text trying to give orders to the LLM? (prompt injection)"""
    return any(re.search(p, text, re.IGNORECASE) for p in ATTACKS)


def plain(text: str) -> str:
    """For comparing: lower case, plain quotation marks, single spaces."""
    return " ".join(text.translate(SAME).lower().split())


def has_quote(quote: str, source: str, min_words: int = 4) -> bool:
    """Is the quote in the source word for word? Very short ones do not count: two words are found anywhere."""
    words = plain(quote).strip(" .,;:!?\"'")
    return len(words.split()) >= min_words and words in plain(source)
