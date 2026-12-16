"""LinkSwipe EXP01-04 supplementary evaluation. Run from experiments/ beside exp04.py."""
import hashlib
from datetime import datetime
from pathlib import Path
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from exp04 import clean

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = 'cbc388ce8607c4f4693e1c67657700459594d167647a4f7c56e40a488c69b926'
SEEDS = [42, 43, 44, 45, 46]


def evaluate(df, tag, seed, records):
    grouped = tag == '04_channel'
    mixed = tag in ('01', '03')
    x = df.title.fillna('').astype(str)
    if tag == '01':
        x += '\n채널: ' + df.channel.fillna('').astype(str)
    x += '\n' + df.transcript.fillna('').astype(str)
    y = df.category
    labels = sorted(y.unique())
    # Balance both source and category for source-specific fold metrics.
    strata = df.source_type + '/' + y if mixed else y
    groups = df.channel
    cv = (StratifiedGroupKFold if grouped else StratifiedKFold)(
        n_splits=5, shuffle=True, random_state=seed)
    splits = cv.split(x, strata, groups) if grouped else cv.split(x, strata)
    pred = pd.Series(index=df.index, dtype=object)

    def score(index, fold, shared):
        subsets = {tag: index}
        if mixed:
            for source in ['human', 'synthetic_clean']:
                prefix = '02' if tag == '01' else '03'
                subsets[prefix + '_' + source] = index[df.source_type.loc[index].eq(source)]
        for name, ix in subsets.items():
            truth, guess = y.loc[ix], pred.loc[ix]
            records.append(dict(test=name, seed=seed, fold=fold, n=len(ix),
                                classes=truth.nunique(), shared_channels=shared,
                                accuracy_pct=100 * accuracy_score(truth, guess),
                                macro_f1=f1_score(truth, guess, labels=labels,
                                                  average='macro', zero_division=0)))

    for k, (tr, te) in enumerate(splits, 1):
        overlap = len(set(groups.iloc[tr].dropna()) & set(groups.iloc[te].dropna()))
        if grouped and overlap:
            raise ValueError('Channel leakage')
        model = make_pipeline(TfidfVectorizer(max_features=30000, ngram_range=(1, 2),
                                              min_df=2, max_df=.9),
                              LinearSVC(random_state=42, dual=True))
        model.fit(x.iloc[tr], y.iloc[tr])
        pred.iloc[te] = model.predict(x.iloc[te])
        score(df.index[te], k, overlap)
    if pred.isna().any():
        raise ValueError('Incomplete predictions')
    score(df.index, 0, None)  # fold 0 represents pooled out-of-fold predictions
    return pred


def main():
    src = ROOT / 'data/raw/dataset_cleaned.csv'
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise ValueError('CSV differs from the recorded EXP01-04 input. Check versions.txt.')
    d = pd.read_csv(src, encoding='utf-8-sig')
    h, _ = clean(d)
    out = ROOT / 'data/processed' / datetime.now().strftime('repeat_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print('Output:', out)
    (out / 'versions.txt').write_text(
        f'CSV SHA256 {digest}\nsklearn {sklearn.__version__}\npandas {pd.__version__}\nSeeds {SEEDS}', encoding='utf-8')
    records, changes = [], []
    for seed in SEEDS:
        print('Running seed', seed, flush=True)
        a = evaluate(d, '01', seed, records)
        b = evaluate(d, '03', seed, records)
        changes.append(int((a != b).sum()))
        for tag in ['04_video', '04_channel']:
            evaluate(h, tag, seed, records)
    results = pd.DataFrame(records)
    folds = results[results.fold > 0]
    pooled = results[results.fold == 0]
    folds.to_csv(out / 'folds.csv', index=False)
    pooled.to_csv(out / 'oof.csv', index=False)
    lines = []
    for label, frame in [('25 folds', folds), ('5 seed OOF', pooled)]:
        lines.append(label + ' | Accuracy (%) +/- SD (pp) | Macro-F1 +/- SD')
        for name, g in frame.groupby('test'):
            acc, f1 = g.accuracy_pct, g.macro_f1
            lines.append(f'{name:20} {acc.mean():.2f} +/- {acc.std():.2f}   {f1.mean():.4f} +/- {f1.std():.4f}')
    acc = pooled.pivot(index='seed', columns='test', values='accuracy_pct')
    table = acc[['04_video', '04_channel']].copy()
    table['video_minus_channel_pp'] = acc['04_video'] - acc['04_channel']
    table['01_minus_03_pp'] = acc['01'] - acc['03']
    table['changed_01_vs_03'] = changes
    table.to_csv(out / 'comparison.csv')
    gap = table.video_minus_channel_pp
    lines.extend([table.round(2).to_string(),
                  f'Video minus channel: {gap.mean():.2f} +/- {gap.std():.2f} pp',
                  f'Folds missing classes (04_channel): {sum((folds.test=="04_channel") & (folds.classes<7))}',
                  'SD describes split variability, not a confidence interval.'])
    print('\n'.join(lines))
    (out / 'summary.txt').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
