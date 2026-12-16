"""Nested, channel-disjoint sigmoid calibration and selective classification.

Run from the repository root. Requires experiments/exp04.py. No network calls.
Review budgets are scenarios, not recommended production thresholds.
"""

from datetime import datetime
from hashlib import sha256
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from exp04 import clean

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "cbc388ce8607c4f4693e1c67657700459594d167647a4f7c56e40a488c69b926"
SEEDS = (42, 43, 44, 45, 46)
BUDGETS = list(range(0, 91, 10))


def splits(y, groups, seed, outer=False):
    """Use the EXP04 outer split. Try fewer inner folds for rare classes."""
    labels = set(y)
    for count in [5] if outer else [3, 2]:
        for offset in range(1 if outer else 20):
            splitter = StratifiedGroupKFold(
                count, shuffle=True, random_state=seed + offset
            )
            parts = list(splitter.split(np.zeros(len(y)), y, groups))
            if any(set(groups[a]) & set(groups[b]) for a, b in parts):
                raise ValueError("Overlapping channels")
            if all(set(y[a]) == labels and set(y[b]) == labels for a, b in parts):
                return parts
    raise ValueError("Cannot build channel-disjoint splits containing every class.")


def base_model():
    return make_pipeline(
        TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2, max_df=0.9),
        LinearSVC(random_state=42, dual=True),
    )


def calibrated(x, y, groups, seed):
    # Fit TF-IDF from scratch inside each calibration split.
    cv = splits(y, groups, seed)
    model = CalibratedClassifierCV(
        estimator=base_model(), method="sigmoid", ensemble=False, cv=cv
    )
    return model.fit(x, y)


def thresholds(x, y, groups, seed):
    """Inner OOF scores only. Ties at the threshold are accepted together."""
    confidence = np.full(len(y), np.nan)
    for i, (tr, val) in enumerate(splits(y, groups, seed)):
        model = calibrated(x[tr], y[tr], groups[tr], seed + 100 + i)
        confidence[val] = model.predict_proba(x[val]).max(axis=1)
    if not np.isfinite(confidence).all():
        raise ValueError("Incomplete inner predictions")
    order = np.sort(confidence)
    return {
        b: (0.0 if b == 0 else float(order[b * len(order) // 100])) for b in BUDGETS
    }


def collect(y, labels, raw, prob, accept):
    pred = labels[prob.argmax(axis=1)]
    right = pred == y
    metrics = {
        "n": len(y),
        "raw_acc": accuracy_score(y, raw),
        "cal_acc": right.mean(),
        "raw_macro_f1": f1_score(y, raw, average="macro", zero_division=0),
        "cal_macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "log_loss": log_loss(y, prob, labels=labels),
        "multiclass_brier": ((prob - (y[:, None] == labels)) ** 2).sum(axis=1).mean(),
    }
    points = []
    for b, yes in accept.items():
        points.append(
            dict(
                budget_pct=b,
                auto=int(yes.sum()),
                review=int((~yes).sum()),
                auto_errors=int((yes & ~right).sum()),
                coverage=100 * yes.mean(),
                auto_accuracy=100 * right[yes].mean() if yes.any() else np.nan,
            )
        )
    return metrics, points


def plot(curve, out):
    fig, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
    for seed, group in curve.groupby("seed"):
        ax.plot(group.coverage, group.auto_accuracy, color="#90abbc", alpha=0.6, lw=1)
    means = curve.groupby("budget_pct")[["coverage", "auto_accuracy"]].mean()
    ax.plot(
        means.coverage,
        means.auto_accuracy,
        "o-",
        color="#006b65",
        lw=2.3,
        label="Mean of 5 outer OOF curves",
    )
    ax.set(
        xlim=(0, 102),
        xlabel="Actual automated coverage (%)",
        ylabel="Accuracy among automatic decisions (%)",
    )
    ax.set_title(
        "LinkSwipe   /   Unseen-channel coverage and accuracy", loc="left", pad=14
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    fig.savefig(out / "coverage_accuracy.png", dpi=190)
    plt.close(fig)


def evaluate(h, out, seeds=SEEDS):
    x = (h.title + "\n" + h.transcript.fillna("")).to_numpy(dtype=str)
    y = h.category.to_numpy(dtype=str)
    groups = h.channel.to_numpy(dtype=str)
    labels = np.unique(y)
    metrics, curves, classes, bins = [], [], [], []
    for seed in seeds:
        print(f"Running seed {seed}", flush=True)
        prob = np.full((len(y), len(labels)), np.nan)
        raw = np.empty(len(y), dtype=object)
        accept = {b: np.zeros(len(y), dtype=bool) for b in BUDGETS}
        for k, (tr, te) in enumerate(splits(y, groups, seed, outer=True), 1):
            inner_seed = 1000 * seed + 10 * k
            limits = thresholds(x[tr], y[tr], groups[tr], inner_seed)
            model = calibrated(x[tr], y[tr], groups[tr], inner_seed + 500)
            if not np.array_equal(model.classes_, labels):
                raise ValueError("Class order mismatch")
            prob[te] = model.predict_proba(x[te])
            raw[te] = base_model().fit(x[tr], y[tr]).predict(x[te])
            for b, limit in limits.items():
                accept[b][te] = prob[te].max(axis=1) >= limit
            m, pts = collect(
                y[te], labels, raw[te], prob[te], {b: a[te] for b, a in accept.items()}
            )
            metrics.append(dict(seed=seed, fold=k, **m))
            for point in pts:
                curves.append(
                    dict(
                        seed=seed,
                        fold=k,
                        threshold=limits[point["budget_pct"]],
                        **point,
                    )
                )
        if not np.isfinite(prob).all():
            raise ValueError("Incomplete outer predictions")
        m, pts = collect(y, labels, raw, prob, accept)
        metrics.append(dict(seed=seed, fold=0, **m))
        curves.extend(dict(seed=seed, fold=0, threshold=np.nan, **p) for p in pts)
        confidence = prob.max(axis=1)
        right = labels[prob.argmax(axis=1)] == y
        for j in range(5):
            selected = np.minimum((confidence * 5).astype(int), 4) == j
            if selected.any():
                bins.append(
                    dict(
                        seed=seed,
                        bin_lower=j / 5,
                        n=int(selected.sum()),
                        confidence=confidence[selected].mean(),
                        accuracy=right[selected].mean(),
                    )
                )
        for b, yes in accept.items():
            for label in labels:
                mask = y == label
                classes.append(
                    dict(
                        seed=seed,
                        budget_pct=b,
                        category=label,
                        n=int(mask.sum()),
                        auto=int(yes[mask].sum()),
                        errors=int((yes & mask & ~right).sum()),
                    )
                )
    m = pd.DataFrame(metrics)
    c = pd.DataFrame(curves)
    for name, frame in [
        ("scores", m),
        ("coverage", c),
        ("class_counts", pd.DataFrame(classes)),
        ("reliability", pd.DataFrame(bins)),
    ]:
        frame.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    oof = c[c.fold == 0]
    plot(oof, out)
    lines = ["Scores are fractions. Coverage and auto accuracy are percentages."]
    for label, subset in [("Fold", m[m.fold > 0]), ("Seed OOF", m[m.fold == 0])]:
        lines.extend(
            [label, subset.iloc[:, 3:].agg(["mean", "std"]).T.round(5).to_string()]
        )
    report = oof.groupby("budget_pct").agg(
        coverage=("coverage", "mean"),
        coverage_sd=("coverage", "std"),
        auto_acc=("auto_accuracy", "mean"),
        auto_acc_sd=("auto_accuracy", "std"),
        valid_seeds=("auto_accuracy", "count"),
        reviews=("review", "mean"),
        auto_errors=("auto_errors", "mean"),
    )
    lines.extend(["Review budget scenarios (outer OOF)", report.round(3).to_string()])
    if len(h) == 245 and round(100 * m[m.fold == 0].raw_acc.mean(), 2) != 81.96:
        lines.append("WARNING: check EXP04 versions and folds; raw baseline differs.")
    print("\n".join(lines))
    (out / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    report.to_csv(out / "coverage_summary.csv")


if __name__ == "__main__":
    source = ROOT / "data/raw/dataset_cleaned.csv"
    if sha256(source.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Input differs from the recorded EXP04 CSV")
    data, _ = clean(pd.read_csv(source, encoding="utf-8-sig"))
    if len(data) != 245 or data.channel.nunique() != 171:
        raise ValueError("Unexpected EXP04 population")
    run = ROOT / "data/processed" / datetime.now().strftime("cal07_%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    print("Output:", run, flush=True)
    (run / "versions.txt").write_text(
        f"{EXPECTED}\nPython {sys.version}\nsklearn {sklearn.__version__}\n"
        f"numpy {np.__version__}\npandas {pd.__version__}\nmatplotlib {matplotlib.__version__}",
        encoding="utf-8",
    )
    evaluate(data, run)
