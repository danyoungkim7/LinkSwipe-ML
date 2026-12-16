"""EXP 05-2: nested, balanced synthetic additions, unchanged human folds.
Run from the repository root with python experiments/exp05_augmentation.py.
Requires exp04.py. No audit vocabulary, CSV text or fitted models are exported.
"""
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from exp04 import clean

ROOT = Path(__file__).resolve().parents[1]
HASH = "cbc388ce8607c4f4693e1c67657700459594d167647a4f7c56e40a488c69b926"
SEEDS = (42, 43, 44, 45, 46)
ORDER_SEED = 2026
DOSES = (0, 35, 70, 105, 140)


def text(df):
    return df.title.fillna("").astype(str) + "\n" + df.transcript.fillna("").astype(str)


def evaluate(h, s, out):
    labels = sorted(h.category.unique())
    if len(labels) != 7 or s.category.value_counts().to_dict() != dict.fromkeys(labels, 20):
        raise ValueError("Expected 7 classes with 20 synthetic examples each.")
    x, y = text(h), h.category
    # Interleave seven shuffled class lists. The same prefixes are used in every fold.
    rng = np.random.default_rng(ORDER_SEED)
    order = np.column_stack([rng.permutation(s.index[s.category == k]) for k in labels]).ravel()
    extra = s.loc[order].reset_index(drop=True)
    xs = text(extra)
    extra[['id','category']].to_csv(out/'synthetic_order_local.csv',index=False,encoding='utf-8-sig')
    rows, predictions, lines = [], [], []
    def score(seed, k, n, true, guess):
        rows.append(dict(seed=seed, fold=k, synthetic=n, test_n=len(true),
                         accuracy_pct=100*accuracy_score(true,guess),
                         macro_f1=f1_score(true,guess,average='macro',labels=labels,zero_division=0)))
    for seed in SEEDS:
        print('Running seed', seed, flush=True)
        cv = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
        splits = list(cv.split(x,y,h.channel))
        if sorted(np.concatenate([te for _,te in splits])) != list(range(len(h))):
            raise ValueError('Invalid OOF coverage')
        pred = pd.DataFrame({'id':h.id,'seed':seed,'true':y,'fold':0})
        for k,(tr,te) in enumerate(splits,1):
            if set(h.channel.iloc[tr]) & set(h.channel.iloc[te]):
                raise ValueError('Shared channel')
            pred.loc[te,'fold']=k
        for n in DOSES:
            guesses = np.empty(len(h),dtype=object)
            for k,(tr,te) in enumerate(splits,1):
                model = make_pipeline(TfidfVectorizer(max_features=30000,ngram_range=(1,2),
                                                      min_df=2,max_df=0.9),
                                      LinearSVC(random_state=42,dual=True))
                model.fit(pd.concat([x.iloc[tr],xs.iloc[:n]],ignore_index=True),
                          pd.concat([y.iloc[tr],extra.category.iloc[:n]],ignore_index=True))
                guesses[te] = model.predict(x.iloc[te])
                score(seed,k,n,y.iloc[te],guesses[te])
            score(seed,0,n,y,guesses)
            pred[f'pred_{n}']=guesses
        predictions.append(pred)
    pd.concat(predictions).to_csv(out/'predictions_local.csv',index=False,encoding='utf-8-sig')
    results = pd.DataFrame(rows)
    for filename,desc,mask in [('folds','25 folds',results.fold>0),('oof','5 seed OOF',results.fold==0)]:
        frame = results[mask].copy()
        base = frame[frame.synthetic==0].set_index(['seed','fold'])
        for col,delta in [('accuracy_pct','delta_pp'),('macro_f1','delta_f1')]:
            frame[delta] = frame[col] - base[col].reindex(pd.MultiIndex.from_frame(frame[['seed','fold']])).to_numpy()
        frame.to_csv(out/(filename+'.csv'),index=False)
        lines.append(desc+' | mean +/- sample SD | deltas vs 0')
        for n,g in frame.groupby('synthetic'):
            def fmt(v):
                return f'{v.mean():.4f} +/- {v.std():.4f}'
            lines.append(f'{n:3d} | Acc% {fmt(g.accuracy_pct)} | F1 {fmt(g.macro_f1)} | dAcc(pp) {fmt(g.delta_pp)} | dF1 {fmt(g.delta_f1)}')
        if filename=='oof':
            if (round(base.accuracy_pct.mean(),2),round(base.macro_f1.mean(),4)) != (81.96,0.8028):
                lines.append('WARNING: EXP04 baseline differs. Check data, versions and folds.')
            lines.append('Macro-F1 change by seed vs 0')
            lines.append(frame.pivot(index='seed',columns='synthetic',values='delta_f1').round(4).to_string())
    print('\n'.join(lines))
    (out/'summary.txt').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    src=ROOT/'data/raw/dataset_cleaned.csv'
    if sha256(src.read_bytes()).hexdigest()!=HASH:
        raise ValueError('Input differs from EXP04')
    df=pd.read_csv(src,encoding='utf-8-sig')
    h,_=clean(df)
    if len(h)!=245 or h.channel.nunique()!=171:
        raise ValueError('Check EXP04 cleaning')
    out=ROOT/'data/processed'/datetime.now().strftime('aug05_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print('Output:',out)
    (out/'versions.txt').write_text(f'Python {sys.version}\npandas {pd.__version__}\nsklearn {sklearn.__version__}\nnumpy {np.__version__}\nCSV SHA256 {HASH}\nOrder {ORDER_SEED}\nSplit seeds {SEEDS}',encoding='utf-8')
    evaluate(h,df[df.source_type.eq('synthetic_clean')].copy(),out)
