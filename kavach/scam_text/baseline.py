"""Baseline scam-script classifier: character n-gram TF-IDF + logistic regression.

Character n-grams work across English, romanised Hinglish and Devanagari Hindi
without a tokenizer per language. Two evaluations:
  random split          - copies of the same template land in train and test (optimistic)
  unseen-template split - whole templates are held out (honest generalisation)

Run from the project root:  python -m kavach.scam_text.baseline
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "scam_text" / "transcripts.csv"
MODEL_PATH = ROOT / "models" / "scam_text_baseline.joblib"


def build_model():
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )


def evaluate(df: pd.DataFrame) -> dict:
    X, y, groups = df["text"], df["label"].to_numpy(), df["template_id"]
    random_pred = cross_val_predict(build_model(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
    unseen_pred = cross_val_predict(build_model(), X, y, cv=GroupKFold(5), groups=groups)

    per_lang = {
        lang: round(f1_score(y[mask], unseen_pred[mask]), 3)
        for lang in ["en", "hg", "hi"]
        for mask in [(df["language"] == lang).to_numpy()]
    }
    return {
        "f1_random_split": round(f1_score(y, random_pred), 3),
        "f1_unseen_templates": round(f1_score(y, unseen_pred), 3),
        "f1_unseen_by_language": per_lang,
        "unseen_pred": unseen_pred,
    }


def top_features(model, n: int = 12) -> tuple[list[str], list[str]]:
    vec, clf = model.named_steps["tfidfvectorizer"], model.named_steps["logisticregression"]
    names, coefs = np.array(vec.get_feature_names_out()), clf.coef_[0]
    order = np.argsort(coefs)
    return list(names[order[-n:]][::-1]), list(names[order[:n]])


def scam_probability(text: str, model=None) -> float:
    model = model or joblib.load(MODEL_PATH)
    return float(model.predict_proba([text])[0, 1])


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    res = evaluate(df)

    print(f"F1, random split:            {res['f1_random_split']}")
    print(f"F1, unseen-template split:   {res['f1_unseen_templates']}   <- the honest number")
    print(f"F1 by language (unseen):     {res['f1_unseen_by_language']}")

    wrong = df[res["unseen_pred"] != df["label"]]
    print(f"\nMistakes on unseen templates: {len(wrong)} of {len(df)}")
    print(wrong.groupby(["category", "language"]).size().sort_values(ascending=False).head(8).to_string())

    model = build_model().fit(df["text"], df["label"])
    scam_feats, normal_feats = top_features(model)
    print(f"\nStrongest scam signals:   {scam_feats}")
    print(f"Strongest normal signals: {normal_feats}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved model trained on all data -> {MODEL_PATH}")
    for t in ["Papa main Rohit, mera phone kho gaya, abhi 20000 bhej do kisi ko mat batana",
              "Beta dinner pe kya banau, aaj jaldi aa jana"]:
        print(f"  {scam_probability(t, model):.2f}  {t}")
