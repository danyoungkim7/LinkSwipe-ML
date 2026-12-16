"""EXP 05-3/4. Matched token masking on unseen Human channels.
Run with exp04.py and exp05_augmentation.py in the same directory.
"""
from datetime import datetime
from hashlib import sha256
import sys
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, accuracy_score
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedGroupKFold
from exp05_augmentation import HASH, ROOT, SEEDS, ORDER_SEED, text
from exp04 import clean

TOP = 10
REPEATS = 10
MASK = 'zzlinkswipemaskzz'
CONDITIONS = ['original','keyword'] + [f'random_{r}' for r in range(REPEATS)]


def train(x, y):
    v = TfidfVectorizer(max_features=30000,ngram_range=(1,2),min_df=2,max_df=.9)
    matrix = v.fit_transform(x)
    if any(MASK in f for f in v.vocabulary_):
        raise ValueError('Mask token collision')
    return v, LinearSVC(random_state=42,dual=True).fit(matrix,y)


def select_words(x, y, models):
    # Only Human training labels. Shared unigrams ensure visibility to both classifiers.
    words = set(models[0][0].vocabulary_).intersection(models[1][0].vocabulary_)
    words = sorted(w for w in words if ' ' not in w)
    if not words:
        raise ValueError('No shared vocabulary')
    mat = TfidfVectorizer(vocabulary=words).fit_transform(x)
    keys = set()
    for label in sorted(set(y)):
        inside = np.asarray(y == label)
        gap = np.asarray(mat[inside].mean(axis=0)-mat[~inside].mean(axis=0)).ravel()
        keys.update(words[i] for i in np.argsort(-gap,kind='stable')[:TOP] if gap[i]>0)
    return keys,set(words)


def variants(doc, tokenize, keys, known, rng):
    tokens = tokenize(doc.lower())
    hit = [i for i,t in enumerate(tokens) if t in keys]
    rest = [i for i,t in enumerate(tokens) if t in known and t not in keys]
    count = min(len(hit),len(rest))
    if not count:
        return [doc]*len(CONDITIONS),len(hit),0
    def mask(indices):
        copy = tokens.copy()
        for i in indices:
            copy[i] = MASK  # outside both vocabularies; blocks bridging bigrams
        return ' '.join(copy)
    chosen = hit if count == len(hit) else rng.choice(hit,count,replace=False)
    return ([doc,mask(chosen)]+[mask(rng.choice(rest,count,replace=False))
                                for _ in range(REPEATS)],len(hit),count)


def contrast(y, pred, labels):
    scores = np.array([[100*accuracy_score(y,p), f1_score(y,p,labels=labels,
                             average='macro',zero_division=0)] for p in pred])
    original,keyword = scores[:2]
    random = scores[2:].mean(axis=0)
    return dict(acc=original[0],key_acc=keyword[0],random_acc=random[0],
                f1=original[1],key_f1=keyword[1],random_f1=random[1],
                excess_pp=random[0]-keyword[0],excess_f1=random[1]-keyword[1])


def run(h,s,out):
    labels = sorted(h.category.unique())
    x,y = text(h),h.category
    rng = np.random.default_rng(ORDER_SEED)
    order = np.column_stack([rng.permutation(s.index[s.category==c]) for c in labels]).ravel()
    extra = s.loc[order]
    rows = []
    for seed in SEEDS:
        print('Running seed',seed,flush=True)
        preds = np.full((2,len(CONDITIONS),len(y)),None,dtype=object)
        counts = np.zeros(len(y),int)
        cv = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
        for k,(tr,te) in enumerate(cv.split(x,y,h.channel),1):
            if set(h.channel.iloc[tr]) & set(h.channel.iloc[te]):
                raise ValueError('Channel overlap')
            models = [train(x.iloc[tr],y.iloc[tr]),
                      train(pd.concat([x.iloc[tr],text(extra)],ignore_index=True),
                            pd.concat([y.iloc[tr],extra.category],ignore_index=True))]
            keys,known = select_words(x.iloc[tr],y.iloc[tr],models)
            tokenize = models[0][0].build_tokenizer()
            rng = np.random.default_rng([2026,seed,k])
            docs = []
            for i in te:
                batch,_,counts[i] = variants(x.iloc[i],tokenize,keys,known,rng)
                docs.append(batch)
            for m,(v,clf) in enumerate(models):
                for j,version in enumerate(zip(*docs)):
                    preds[m,j,te] = clf.predict(v.transform(list(version)))
                rows.append(dict(seed=seed,fold=k,synthetic=m*len(s),n=len(te),
                    masked_docs=int((counts[te]>0).sum()),masked_tokens=int(counts[te].sum()),
                    **contrast(y.iloc[te],preds[m][:,te],labels)))
        if any(z is None for z in preds.flat):
            raise ValueError('Missing predictions')
        for m in range(2):
            rows.append(dict(seed=seed,fold=0,synthetic=m*len(s),n=len(y),
                masked_docs=int((counts>0).sum()),masked_tokens=int(counts.sum()),
                **contrast(y,preds[m],labels)))
    df = pd.DataFrame(rows)
    lines = ['Excess drop = random score minus keyword score. Positive means greater keyword sensitivity.']
    for pooled in [False,True]:
        part = df[df.fold.eq(0)==pooled]
        name = 'oof' if pooled else 'folds'
        part.to_csv(out/(name+'.csv'),index=False)
        lines.append(name+' | mean +/- sample SD')
        def fmt(a):
            return f'{a.mean():.4f} +/- {a.std():.4f}'
        for dose,g in part.groupby('synthetic'):
            lines.append(f'Added {dose}: masked docs {g.masked_docs.sum()}/{g.n.sum()} across splits')
            for metric in ['acc','key_acc','random_acc','f1','key_f1','random_f1','excess_pp','excess_f1']:
                lines.append(f'  {metric}: {fmt(g[metric])}')
        gaps = {}
        for column in ['excess_f1','excess_pp']:
            t = part.pivot(index=['seed','fold'],columns='synthetic',values=column)
            gaps[column] = t[len(s)] - t[0]
            lines.append(f'Augmented minus baseline {column}: {fmt(gaps[column])}')
        if pooled:
            lines.append(pd.DataFrame(gaps).round(4).to_string())
            acc = part.groupby('synthetic').acc.mean().round(4).tolist()
            if acc != [81.9592,82.2857]:
                lines.append('WARNING: unmasked accuracy differs from EXP 05-2; check versions and splits.')
    print('\n'.join(lines))
    (out/'summary.txt').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    src = ROOT/'data/raw/dataset_cleaned.csv'
    if sha256(src.read_bytes()).hexdigest()!=HASH:
        raise ValueError('Input changed since EXP 05-2')
    d = pd.read_csv(src,encoding='utf-8-sig')
    h,_ = clean(d)
    s = d[d.source_type.eq('synthetic_clean')].copy()
    out = ROOT/'data/processed'/datetime.now().strftime('mask05_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print('Output:',out)
    (out/'versions.txt').write_text(f'{sys.version}\npandas {pd.__version__}\nsklearn {sklearn.__version__}\nnumpy {np.__version__}\n{HASH}\n{SEEDS} top {TOP} random {REPEATS}',encoding='utf-8')
    run(h,s,out)
