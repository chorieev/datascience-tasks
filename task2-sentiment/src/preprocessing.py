import re

# Normalize apostrophe-like characters used in Uzbek Latin (o‘, g‘, ’) to a single '
# Includes U+2018/U+2019 (typographic quotes), U+02BB/U+02BC (modifier letters), backtick, acute, prime.
APOSTROPHES = r"[‘’‛ʻʼʽʾ`´′]"

url_re = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
email_re = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
num_re = re.compile(r"\b\d+(?:[\.,]\d+)?\b")
multi_space = re.compile(r"\s+")
rep_punct = re.compile(r"([!?.,])\1{1,}")

# Invisible emoji modifiers: variation selectors, zero-width joiner, skin-tone modifiers.
# They are removed first so they can never be mistaken for a sentiment emoji themselves.
emoji_modifiers = re.compile(r"[︎️‍\U0001F3FB-\U0001F3FF]")

# Small, practical emoji lexicons for sentiment signal (single code points only)
POS_EMOJIS = ["😀", "😃", "😄", "😁", "😆", "😊", "😍", "🤩", "🙂", "😉", "👍",
              "❤", "💖", "💗", "💙", "💚", "💛", "💜", "✨", "🎉", "👏", "🔥"]
NEG_EMOJIS = ["😡", "😠", "😞", "😟", "😢", "😭", "👎", "💔", "😤", "😣", "😖", "😫", "😩"]
pos_emo = frozenset(POS_EMOJIS)
neg_emo = frozenset(NEG_EMOJIS)


def normalize_emojis(text: str) -> str:
    """Replace common emojis with EMO_POS / EMO_NEG tokens."""
    text = emoji_modifiers.sub("", text)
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
