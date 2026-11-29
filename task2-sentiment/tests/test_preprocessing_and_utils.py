import pandas as pd
import pytest

from src.evaluate import compute_metrics
from src.preprocessing import clean_uzbek
from src.utils import deduplicate, stratified_sample, train_val_test_split


@pytest.mark.parametrize("raw", ["zo‘r", "zo’r", "zoʻr", "zoʼr", "zo`r", "zo'r"])
def test_all_apostrophe_variants_normalised(raw):
    assert clean_uzbek(raw) == "zo'r"


def test_emoji_modifiers_are_not_sentiment():
    # U+FE0F (variation selector) and skin tones must not create extra tokens
    assert clean_uzbek("✌️") == "✌"
    assert clean_uzbek("👍🏻") == "EMO_POS"
    assert clean_uzbek("❤️") == "EMO_POS"
    assert clean_uzbek("👎") == "EMO_NEG"


def test_placeholders_and_punctuation():
    assert clean_uzbek("Narxi 150000 so'm!!! www.uzum.uz") == "narxi <NUM> so'm! <URL>"
    assert clean_uzbek("  ") == ""
    assert clean_uzbek(None) == ""


def _toy_df():
    return pd.DataFrame({
        "text": ["a", "a", "b", "b", "c", "d"],
        "sentiment": ["positive", "positive", "positive", "negative", "neutral", "negative"],
    })


def test_deduplicate_collapses_duplicates_and_drops_conflicts():
    out, report = deduplicate(_toy_df())
    assert sorted(out["text"]) == ["a", "c", "d"]     # "b" has conflicting labels
    assert report == {"rows_raw": 6, "conflicting_texts_dropped": 1, "rows_after_dedup": 3}


def _balanced(n=300):
    labels = ["positive"] * (n // 2) + ["negative"] * (n // 3) + ["neutral"] * (n - n // 2 - n // 3)
    return pd.DataFrame({"text": [f"t{i}" for i in range(n)], "sentiment": labels})


def test_stratified_sample_keeps_label_column_and_ratio():
    df = _balanced()
    s = stratified_sample(df, "sentiment", 60, random_state=0)
    assert "sentiment" in s.columns and len(s) == 60
    assert s["sentiment"].value_counts(normalize=True)["positive"] == pytest.approx(0.5, abs=0.02)


def test_train_val_test_split_is_disjoint_and_complete():
    df = _balanced()
    tr, va, te = train_val_test_split(df, "sentiment", 0.1, 0.1, random_state=0)
    assert len(tr) + len(va) + len(te) == len(df)
    assert not (set(tr.text) & set(va.text) or set(tr.text) & set(te.text) or set(va.text) & set(te.text))
    assert len(te) == 30 and abs(len(va) - 30) <= 1   # sklearn rounds the second split up


def test_metrics_macro_f1_penalises_majority_guessing():
    y_true = ["positive"] * 8 + ["negative", "neutral"]
    y_pred = ["positive"] * 10
    m = compute_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.8)
    assert m["macro_f1"] < 0.35
    assert m["confusion_matrix"][2] == [0, 0, 8]
