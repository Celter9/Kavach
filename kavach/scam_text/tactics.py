"""Manipulation-tactic tagging for call transcripts.

Instead of only "scam / not scam", Kavach names the social-engineering tactics a
caller is using: urgency, authority, secrecy, fear, payment, credentials, reward.
  - TacticTagger: multi-label classifier (character n-gram TF-IDF + logistic regression)
  - cue_spans():  finds the words behind each detected tactic, for highlighting

Run from the project root:  python -m kavach.scam_text.tactics
"""
from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline

from kavach.scam_text.templates import TACTIC_NAMES

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "scam_text" / "transcripts.csv"
MODEL_PATH = ROOT / "models" / "tactic_tagger.joblib"

CUES = {
    "urgency": ["right now", "right away", "immediately", "quickly", "tonight", "urgent", "today",
                "abhi", "jaldi", "turant", "aaj hi", "aaj raat", "अभी", "जल्दी", "तुरंत", "आज ही", "आज रात", "ज़रूरी"],
    "authority": ["police", "inspector", "cbi", "enforcement directorate", "customs", "trai", "narcotics",
                  "head office", "officer", "पुलिस", "इंस्पेक्टर", "कस्टम", "सरकारी"],
    "secrecy": ["don't tell", "do not tell", "confidential", "do not disconnect", "kisi ko mat", "mat batana",
                "batana mat", "call cut mat", "किसी को मत", "मत बताना", "मत बताइए", "हटिए मत"],
    "fear": ["arrest", "blocked", "block", "case", "seized", "suspended", "legal", "freeze", "will be cut",
             "kat jayega", "band ho", "case ban", "अरेस्ट", "गिरफ्तारी", "केस", "बंद हो जाएगा", "कट जाएगा", "ब्लॉक"],
    "payment": ["transfer", "send", "pay ", "payment", "deposit", "invest", "bhej", "jama", "lagao", "pay karo",
                "भेज", "जमा", "पेमेंट", "ट्रांसफर", "लगाइए"],
    "credentials": ["otp", "pin", "card number", "card details", "install", "download", "link",
                    "ओटीपी", "पिन", "लिंक", "ऐप डाउनलोड", "कार्ड नंबर"],
    "reward": ["earn", "double", "selected", "work from home", "part time", "kamao", "ghar baithe",
               "डबल", "कमाइए", "घर बैठे"],
}


def to_matrix(tactic_col: pd.Series) -> np.ndarray:
    sets = [set(t.split("|")) if isinstance(t, str) and t else set() for t in tactic_col]
    return np.array([[int(name in s) for name in TACTIC_NAMES] for s in sets])


class CueFeatures(BaseEstimator, TransformerMixin):
    """One count per tactic of how many of its cue words appear: domain knowledge that
    carries over to wordings the classifier has never seen."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            lowered = text.lower()
            rows.append([min(3, sum(cue.lower() in lowered for cue in CUES[t])) for t in TACTIC_NAMES])
        return csr_matrix(np.array(rows, dtype=float))


def build_tagger(cue_weight: float = 2.0):
    features = FeatureUnion(
        [("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
         ("cues", CueFeatures())],
        transformer_weights={"chars": 1.0, "cues": cue_weight},
    )
    return make_pipeline(features, OneVsRestClassifier(LogisticRegression(max_iter=3000, class_weight="balanced")))


WORD_CHAR = re.compile(r"[\wऀ-ॿ]")


def cue_spans(text: str, tactics: list[str]) -> list[dict]:
    """Character spans of cue words for the given tactics, for transcript highlighting."""
    lowered = text.lower()
    found = []
    for tactic in tactics:
        for cue in CUES.get(tactic, []):
            for m in re.finditer(re.escape(cue.lower()), lowered):
                start, end = m.start(), m.end()
                # widen to the whole word ("send" in "sending"); Devanagari vowel signs aren't \w
                while start > 0 and WORD_CHAR.match(text[start - 1]):
                    start -= 1
                while end < len(text) and WORD_CHAR.match(text[end]):
                    end += 1
                found.append({"tactic": tactic, "start": start, "end": end, "text": text[start:end]})
    # keep the longest match where cues overlap ("blocked" over "block")
    found.sort(key=lambda s: (s["start"], -(s["end"] - s["start"])))
    spans, last_end = [], -1
    for s in found:
        if s["start"] >= last_end:
            spans.append(s)
            last_end = s["end"]
    return spans


class TacticTagger:
    """Tactic probabilities plus a scam score learned on top of them."""

    def __init__(self, bundle: dict | None = None):
        bundle = bundle or joblib.load(MODEL_PATH)
        self.tagger, self.scorer = bundle["tagger"], bundle["scorer"]

    def tactic_probs(self, text: str) -> np.ndarray:
        return self.tagger.predict_proba([text])[0]

    def analyze(self, text: str, threshold: float = 0.5) -> dict:
        probs = self.tactic_probs(text)
        tactics = {n: round(float(p), 3) for n, p in zip(TACTIC_NAMES, probs) if p >= threshold}
        return {
            "scam_score": round(float(self.scorer.predict_proba(probs.reshape(1, -1))[0, 1]), 3),
            "tactics": tactics,
            "highlights": cue_spans(text, list(tactics)),
        }


def out_of_fold_probs(df: pd.DataFrame) -> np.ndarray:
    """Tactic probabilities for every transcript from a model that never saw its template."""
    X, Y, groups = df["text"], to_matrix(df["tactics"]), df["template_id"]
    probs = np.zeros(Y.shape)
    for train_idx, test_idx in GroupKFold(5).split(X, Y, groups):
        model = build_tagger().fit(X.iloc[train_idx], Y[train_idx])
        probs[test_idx] = model.predict_proba(X.iloc[test_idx])
    return probs


def evaluate(df: pd.DataFrame) -> dict:
    Y, y = to_matrix(df["tactics"]), df["label"].to_numpy()
    probs = out_of_fold_probs(df)
    pred = (probs >= 0.5).astype(int)
    per_tactic = {n: round(f1_score(Y[:, i], pred[:, i]), 3) for i, n in enumerate(TACTIC_NAMES)}
    # scorer evaluated with a second grouped split over the out-of-fold tactic probabilities
    scam_pred = np.zeros_like(y)
    for train_idx, test_idx in GroupKFold(5).split(probs, y, df["template_id"]):
        scorer = LogisticRegression(class_weight="balanced").fit(probs[train_idx], y[train_idx])
        scam_pred[test_idx] = scorer.predict(probs[test_idx])
    by_lang = {lang: round(f1_score(y[m], scam_pred[m]), 3)
               for lang in ["en", "hg", "hi"] for m in [(df["language"] == lang).to_numpy()]}
    return {
        "tactic_micro_f1_unseen_templates": round(f1_score(Y, pred, average="micro"), 3),
        "per_tactic_f1": per_tactic,
        "scam_f1_unseen_templates": round(f1_score(y, scam_pred), 3),
        "scam_f1_by_language": by_lang,
        "normal_calls_flagged": int(scam_pred[y == 0].sum()),
        "scam_calls_missed": int((1 - scam_pred[y == 1]).sum()),
        "_oof_probs": probs,
    }


def early_warning_curve(df: pd.DataFrame, fractions=(0.25, 0.5, 0.75, 1.0)) -> dict[str, float]:
    """Scam-detection F1 when only the first part of each call transcript is available."""
    X, Y, y, groups = df["text"], to_matrix(df["tactics"]), df["label"].to_numpy(), df["template_id"]
    preds = {f: np.zeros_like(y) for f in fractions}
    for train_idx, test_idx in GroupKFold(5).split(X, Y, groups):
        tagger = build_tagger().fit(X.iloc[train_idx], Y[train_idx])
        scorer = LogisticRegression(class_weight="balanced").fit(tagger.predict_proba(X.iloc[train_idx]), y[train_idx])
        for f in fractions:
            cut = [" ".join(t.split()[: max(1, int(len(t.split()) * f))]) for t in X.iloc[test_idx]]
            preds[f][test_idx] = scorer.predict(tagger.predict_proba(cut))
    return {f"first {int(f * 100)}%": round(f1_score(y, preds[f]), 3) for f in fractions}


def train_and_save(df: pd.DataFrame, oof_probs: np.ndarray) -> TacticTagger:
    tagger = build_tagger().fit(df["text"], to_matrix(df["tactics"]))
    scorer = LogisticRegression(class_weight="balanced").fit(oof_probs, df["label"].to_numpy())
    bundle = {"tagger": tagger, "scorer": scorer}
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    return TacticTagger(bundle)


def main() -> None:
    df = pd.read_csv(DATA_PATH, keep_default_na=False)
    res = evaluate(df)
    for k, v in res.items():
        if not k.startswith("_"):
            print(f"{k}: {v}")

    tagger = train_and_save(df, res["_oof_probs"])
    print(f"\nSaved -> {MODEL_PATH}\n")
    for t in ["Papa main Rohit, mera phone kho gaya, abhi 20000 bhej do aur mummy ko mat batana",
              "Beta aaj jaldi ghar aa jana, khana bana rahi hoon",
              "This is the bank, your card is blocked, tell me the OTP right now"]:
        out = tagger.analyze(t)
        print(f"{t}\n   scam score {out['scam_score']}  tactics {out['tactics']}  "
              f"cues {[s['text'] for s in out['highlights']]}")


if __name__ == "__main__":
    # run through the package import so pickled classes resolve to kavach.scam_text.tactics
    from kavach.scam_text import tactics

    tactics.main()
