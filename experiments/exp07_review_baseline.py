"""EXP 07-2: confidence-based review vs random review vs oracle review.

Uses only the fold-level counts saved by exp07_calibration.py (coverage.csv).
No model is retrained. Run from the repository root:

    python experiments/exp07_review_baseline.py [data/processed/cal07_...]

For every seed, outer fold and review budget, the confidence policy sent
`review` videos to a person. The baselines review the same number of videos
in the same fold:

- random: videos chosen uniformly at random. The number of errors caught
  follows a hypergeometric distribution, so the expectation is exact and the
  spread is simulated.
- oracle: a perfect reviewer queue that contains every error first, so
  max(0, errors - review) errors stay in automatic decisions.
"""

from datetime import datetime
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DRAWS = 100_000
SIM_SEED = 2026


def latest_run():
    runs = sorted((ROOT / "data/processed").glob("cal07_*"))
    if not runs:
        raise FileNotFoundError("Run experiments/exp07_calibration.py first.")
    return runs[-1]


def load(run):
    df = pd.read_csv(run / "coverage.csv", encoding="utf-8-sig")
    folds = df[df.fold > 0].copy()
    folds["n"] = folds.auto + folds.review
    base = folds[folds.budget_pct == 0].set_index(["seed", "fold"])
    if (base.review != 0).any():
        raise ValueError("Budget 0 must review nothing.")
    folds["errors"] = base.auto_errors.reindex(
        pd.MultiIndex.from_frame(folds[["seed", "fold"]])
    ).to_numpy()
    if (folds.auto_errors > folds.errors).any():
        raise ValueError("Automatic errors exceed total errors.")
    # The fold-level counts must add up to the saved seed OOF rows.
    oof = df[df.fold == 0].set_index(["seed", "budget_pct"])
    sums = folds.groupby(["seed", "budget_pct"])[["auto", "review", "auto_errors"]].sum()
    if not sums.equals(oof[["auto", "review", "auto_errors"]].loc[sums.index]):
        raise ValueError("Fold counts do not match the OOF rows.")
    return folds


def compare(folds, rng):
    rows, sims = [], {}
    for (seed, budget), g in folds.groupby(["seed", "budget_pct"]):
        n, k, r = g.n.to_numpy(), g.errors.to_numpy(), g.review.to_numpy()
        caught = sum(
            rng.hypergeometric(ki, ni - ki, ri, size=DRAWS) if ri else np.zeros(DRAWS, int)
            for ni, ki, ri in zip(n, k, r)
        )
        random_left = k.sum() - caught
        sims[(seed, budget)] = random_left
        confidence = int(g.auto_errors.sum())
        oracle = int(np.maximum(0, k - r).sum())
        expected = float((k * (n - r) / n).sum())
        rows.append(
            dict(
                seed=seed,
                budget_pct=budget,
                n=int(n.sum()),
                review=int(r.sum()),
                errors=int(k.sum()),
                confidence_errors=confidence,
                random_expected=expected,
                random_p025=float(np.percentile(random_left, 2.5)),
                random_p975=float(np.percentile(random_left, 97.5)),
                random_le_confidence=float((random_left <= confidence).mean()),
                oracle_errors=oracle,
            )
        )
    table = pd.DataFrame(rows)
    gap = table.random_expected - table.oracle_errors
    table["captured_share"] = np.where(
        gap > 0, (table.random_expected - table.confidence_errors) / gap, np.nan
    )
    return table, sims


def summarize(table, sims):
    lines, rows = [], []
    for budget, g in table.groupby("budget_pct"):
        # Distribution of the 5-seed mean under random review.
        mean_random = np.mean([sims[(s, budget)] for s in g.seed], axis=0)
        conf = g.confidence_errors.mean()
        rows.append(
            dict(
                budget_pct=budget,
                coverage=100 * (1 - g.review.sum() / g.n.sum()),
                review=g.review.mean(),
                errors_all_auto=g.errors.mean(),
                confidence=conf,
                confidence_sd=g.confidence_errors.std(),
                random=g.random_expected.mean(),
                random_p025=np.percentile(mean_random, 2.5),
                random_p975=np.percentile(mean_random, 97.5),
                random_le_confidence=(mean_random <= conf).mean(),
                oracle=g.oracle_errors.mean(),
                reduction_vs_random_pct=100 * (1 - conf / g.random_expected.mean())
                if g.random_expected.mean() > 0
                else np.nan,
                captured_share_pct=100 * g.captured_share.mean(),
            )
        )
    summary = pd.DataFrame(rows)
    lines.append(
        "Automatic errors per 245 videos, mean of 5 seed OOF runs. "
        "Random interval: 2.5-97.5 percentile of the 5-seed mean "
        f"over {DRAWS:,} simulated review draws per fold."
    )
    lines.append(summary.round(3).to_string(index=False))
    b20 = summary[summary.budget_pct == 20].iloc[0]
    reduction = b20.errors_all_auto - b20.confidence
    from_volume = b20.errors_all_auto - b20.random
    lines.append(
        "\nBudget 20: total reduction {:.1f} = {:.1f} from fewer automatic "
        "decisions (random review) + {:.1f} from confidence ranking.".format(
            reduction, from_volume, reduction - from_volume
        )
    )
    return summary, "\n".join(lines)


def plot(summary, path):
    fig, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
    x = summary.coverage
    ax.fill_between(x, summary.random_p025, summary.random_p975, color="#c9c9c9",
                    alpha=0.5, label="Random review, 95% simulation range")
    ax.plot(x, summary.random, "o--", color="#7a7a7a", lw=1.8, label="Random review")
    ax.plot(x, summary.confidence, "o-", color="#006b65", lw=2.3,
            label="Confidence-based review")
    ax.plot(x, summary.oracle, "o:", color="#b5651d", lw=1.8,
            label="Oracle review (perfect)")
    ax.invert_xaxis()
    ax.set(xlabel="Automated coverage (%)",
           ylabel="Errors left in automatic decisions (of 245)",
           ylim=(0, None))
    ax.set_title("LinkSwipe   /   Same review volume, different review choice",
                 loc="left", pad=14)
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    fig.savefig(path, dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_run()
    folds = load(run)
    table, sims = compare(folds, np.random.default_rng(SIM_SEED))
    summary, text = summarize(table, sims)
    out = ROOT / "data/processed" / datetime.now().strftime("review07_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    table.to_csv(out / "by_seed.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    (out / "summary.txt").write_text(f"Source: {run.name}\n{text}", encoding="utf-8")
    (ROOT / "reports/figures").mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(ROOT / "reports/exp07_review_baseline.csv", index=False)
    plot(summary, ROOT / "reports/figures/review_baseline.png")
    print(f"Source: {run.name}\nOutput: {out}\n{text}")
