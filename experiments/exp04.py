import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score


def clean(df):
    h = df.loc[df.source_type.eq("human")].copy()
    for col in ["channel", "title", "video_id"]:
        h[col] = h[col].fillna("").str.strip()
    broken = h.video_id.eq("#NAME?")
    h.loc[broken, "video_id"] = h.loc[broken, "url"].str.extract(
        r"(?:youtu\.be/|[?&]v=)([A-Za-z0-9_-]{11})(?=[?&#]|$)", expand=False)
    if not h.video_id.str.fullmatch(r"[A-Za-z0-9_-]{11}", na=False).all():
        raise ValueError("Unresolved video IDs. Check URLs.")
    if h.groupby("video_id")[["category", "channel", "title"]].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Conflicting metadata for a repeated video. Review first.")
    # Stable tie-break only. Transcript length does not establish quality.
    h = h.sort_values("id", key=lambda s: pd.to_numeric(s))
    h["reason"] = ""
    h.loc[h.video_id.duplicated(), "reason"] = "duplicate_video_keep_lowest_id"
    h.loc[h.channel.eq(""), "reason"] = "unknown_channel"
    kept = h[h.reason.eq("")].drop(columns="reason").reset_index(drop=True)
    print("Human:", len(h), "IDs recovered:", int(broken.sum()),
          "Eligible:", len(kept), "Channels:", kept.channel.nunique())
    return kept, h[h.reason.ne("")]


def evaluate(h, out):
    x = h.title + "\n" + h.transcript.fillna("")
    y, groups = h.category, h.channel
    labels = sorted(y.unique())
    rows = []
    for name, cv in [("video", StratifiedKFold(5, shuffle=True, random_state=42)),
                     ("channel", StratifiedGroupKFold(5, shuffle=True, random_state=42))]:
        splits = cv.split(x, y, groups) if name == "channel" else cv.split(x, y)
        pred = pd.Series(index=h.index, dtype=object)
        folds = pd.Series(index=h.index, dtype="Int64")
        for k, (tr, te) in enumerate(splits, 1):
            overlap = len(set(groups.iloc[tr]) & set(groups.iloc[te]))
            if name == "channel" and overlap:
                raise ValueError("Channel overlap")
            model = make_pipeline(TfidfVectorizer(max_features=30000, ngram_range=(1, 2),
                                                  min_df=2, max_df=0.9),
                                  LinearSVC(random_state=42, dual=True))
            model.fit(x.iloc[tr], y.iloc[tr])
            pred.iloc[te] = model.predict(x.iloc[te])
            folds.iloc[te] = k
            rows.append([name, k, len(te), overlap, accuracy_score(y.iloc[te], pred.iloc[te]),
                         f1_score(y.iloc[te], pred.iloc[te], labels=labels, average="macro", zero_division=0)])
        if pred.isna().any():
            raise ValueError("Missing predictions")
        h[name + "_fold"] = folds
        h[name + "_prediction"] = pred
        acc = accuracy_score(y, pred)
        f1 = f1_score(y, pred, labels=labels, average="macro", zero_division=0)
        rows.append([name, "OOF", len(h), None, acc, f1])
        print(f"{name} OOF Accuracy={acc:.2%} Macro-F1={f1:.4f}")
    pd.DataFrame(rows, columns=["split", "fold", "n", "shared_channels", "accuracy", "macro_f1"]).to_csv(
        out / "metrics.csv", index=False)
    h[["id", "category", "video_fold", "video_prediction", "channel_fold",
       "channel_prediction"]].to_csv(out / "predictions.csv", index=False, encoding="utf-8-sig")


