import re

# Normalize different apostrophe-like characters to a single apostrophe '
APOSTROPHES = r"[’ʻʼ`´ʽʾ]"

url_re = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
email_re = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
num_re = re.compile(r"\b\d+(?:[\.,]\d+)?\b")
multi_space = re.compile(r"\s+")
rep_punct = re.compile(r"([!?.,])\1{1,}")

# Small, practical emoji lexicons for sentiment signal
pos_emo = set("😀😃😄😁😆😊😍🤩🙂😉👍❤️❤💖💗💙💚💛💜✨🎉")
neg_emo = set("😡😠😞😟😢😭👎💔😤😣😖😫😩")

def normalize_emojis(text: str) -> str:
    """Replace common emojis with EMO_POS / EMO_NEG tokens."""
    out = []
    for ch in text:
        if ch in pos_emo:
            out.append(" EMO_POS ")
        elif ch in neg_emo:
            out.append(" EMO_NEG ")
        else:
            out.append(ch)
    return "".join(out)

def clean_uzbek(text: str) -> str:
    """
    Basic Uzbek-oriented cleaning:
    - lowercase
    - normalize apostrophes to '
    - map emojis to EMO_POS / EMO_NEG
    - replace url/email/number with placeholders
    - collapse repeated punctuation and whitespace
    """
    if not isinstance(text, str):
        return ""
    t = text.strip().lower()
    t = re.sub(APOSTROPHES, "'", t)
    t = normalize_emojis(t)
    t = url_re.sub(" <URL> ", t)
    t = email_re.sub(" <EMAIL> ", t)
    t = num_re.sub(" <NUM> ", t)
    t = rep_punct.sub(r"\1", t)
    t = multi_space.sub(" ", t).strip()
    return t
