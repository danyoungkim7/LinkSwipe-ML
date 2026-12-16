"""Reproduce the original split and compare video and channel validation."""
import hashlib
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from exp04 import clean, evaluate

ROOT = Path(__file__).resolve().parents[1]


def baseline(df, out):
    tr, te = train_test_split(df.index, test_size=.2, random_state=42,
                              stratify=df.category)
    predictions = df.loc[te, ["id", "category", "source_type"]].copy()
    summary = []
    for tag, channel in [("EXP01", True), ("EXP03", False)]:
        text = df.title.fillna("").astype(str)
        if channel:
            text += "\n채널: " + df.channel.fillna("").astype(str)
        text += "\n" + df.transcript.fillna("").astype(str)
        pipe = make_pipeline(TfidfVectorizer(max_features=30000, ngram_range=(1, 2),
                                             min_df=2, max_df=.9),
                             LinearSVC(random_state=42, dual=True))
        pipe.fit(text.loc[tr], df.category.loc[tr])
        predictions[tag] = pipe.predict(text.loc[te])
        for source, part in [("all", predictions), *predictions.groupby("source_type")]:
            label = "EXP02" if channel and source != "all" else tag
            acc = accuracy_score(part.category, part[tag])
            macro = f1_score(part.category, part[tag], average="macro", zero_division=0)
            summary.append([label, channel, source, len(part), acc, macro])
            print(f"{label} {source} n={len(part)} Accuracy={acc:.2%} Macro-F1={macro:.4f}")
    print("Changed predictions:", int((predictions.EXP01 != predictions.EXP03).sum()))
    predictions.to_csv(out / "baseline_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary, columns=["experiment", "with_channel", "source", "n",
                                   "accuracy", "macro_f1"]).to_csv(out / "baseline.csv", index=False)


if __name__ == "__main__":
    src = ROOT / "data/raw/dataset_cleaned.csv"
    df = pd.read_csv(src, encoding="utf-8-sig")
    if df.category.fillna("").str.strip().eq("").any():
        raise ValueError("Review missing category labels before training.")
    out = ROOT / "data/processed" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output:", out)
    (out / "versions.txt").write_text(
        f"Python {sys.version}\npandas {pd.__version__}\nsklearn {sklearn.__version__}\n"
        f"CSV SHA256 {hashlib.sha256(src.read_bytes()).hexdigest()}\n", encoding="utf-8")
    baseline(df, out)
    data, excluded = clean(df)
    data.to_csv(out / "human_eval.csv", index=False, encoding="utf-8-sig")
    excluded[["id", "reason"]].to_csv(out / "excluded.csv", index=False)
    evaluate(data, out)
