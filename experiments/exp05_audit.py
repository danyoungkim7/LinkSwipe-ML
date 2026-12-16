"""EXP 05-1. Descriptive checks only. Place next to exp04.py.
No model fitting for prediction. Do not reuse audit vocabulary in evaluation.
"""
from pathlib import Path
from datetime import datetime
from hashlib import sha256
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from exp04 import clean

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = 'cbc388ce8607c4f4693e1c67657700459594d167647a4f7c56e40a488c69b926'


def audit(d, out):
    lines = []
    def report(line):
        lines.append(str(line))
        print(line)

    for c in ['title','transcript','notes','url','category']:
        d[c] = d[c].fillna('').astype(str).str.strip()
    flagged = d[(d.source_type == 'human') & d.notes.str.contains('빈 행')].copy()
    cols = ['title','transcript','url','category']
    missing = flagged[cols].eq('')
    report(f'Human template notes: {len(flagged)} | blank counts: {missing.sum().to_dict()}')
    report(f'Both title and transcript empty: {int((missing.title & missing.transcript).sum())}')
    flagged[['id']].join(missing.add_prefix('blank_')).to_csv(out/'template_check.csv',index=False)
    h, _ = clean(d)
    s = d[d.source_type.eq('synthetic_clean')].copy()
    report(f'Synthetic notes with signal editing: {s.notes.str.contains("핵심 신호 강화").sum()}/{len(s)}')
    z = pd.concat([h,s],ignore_index=True)
    z['text'] = (z.title+' '+z.transcript).str.replace(r'\s+', ' ', regex=True).str.strip().str.lower()
    if z.text.eq('').any() or z.category.eq('').any():
        raise ValueError('Review empty inputs or categories before augmentation.')
    hi = np.arange(len(h))
    si = np.arange(len(h),len(z))
    # Shared audit-only space. Pairwise means omit self-pairs and weight categories equally.
    vec = TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
    x = vec.fit_transform(z.text)
    sim = (x @ x.T).toarray()
    terms = vec.get_feature_names_out()
    rows, keywords = [], []
    for (cat, source), g in z.groupby(['category','source_type']):
        ids = g.index.to_numpy()
        pairs = sim[np.ix_(ids,ids)][np.triu_indices(len(ids),1)]
        mean = np.asarray(x[ids].mean(axis=0)).ravel()
        top = mean.argsort()[::-1][:10]
        for j in top:
            if mean[j] > 0:
                keywords.append([cat,source,terms[j],mean[j]])
        rows.append(dict(category=cat,source=source,n=len(g),
                         title_chars_median=g.title.str.len().median(),
                         transcript_chars_median=g.transcript.str.len().median(),
                         blank_transcripts=g.transcript.eq('').sum(),
                         within_cosine=pairs.mean() if len(pairs) else np.nan,
                         top10_weight_share=mean[top].sum()/mean.sum() if mean.sum() else np.nan))
    stats = pd.DataFrame(rows)
    stats.to_csv(out/'by_category.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(keywords, columns=['category','source','term','mean_tfidf']).to_csv(
        out/'keywords_local.csv',index=False,encoding='utf-8-sig')
    report('Category means (equal weight per category):')
    report(stats.groupby('source')[['title_chars_median','transcript_chars_median',
                                    'within_cosine','top10_weight_share']].mean().round(4).to_string())
    report('Within-category mean cosine:')
    report(stats.pivot(index='category',columns='source',values='within_cosine').round(4).to_string())
    # Character n-grams screen for close matches, not proof of synthetic provenance.
    chars = TfidfVectorizer(analyzer='char',ngram_range=(3,3),sublinear_tf=True).fit_transform(z.text)
    cross = (chars[si] @ chars[hi].T).toarray()
    nearest = cross.argmax(axis=1)
    review = pd.DataFrame({'synthetic_id':s.id.to_numpy(),'human_id':h.id.to_numpy()[nearest],
                           'cosine':cross.max(axis=1)})
    review.sort_values('cosine',ascending=False).to_csv(out/'nearest_local.csv',index=False)
    for field in ['title','text']:
        v = z[field].str.lower().str.replace(r'\s+', ' ',regex=True).str.strip()
        hits = v.iloc[si].isin(v.iloc[hi]) & v.iloc[si].ne('')
        report(f'Synthetic rows with exact normalized Human {field} match: {hits.sum()}')
    report(f'Max cross-source char cosine: {cross.max():.4f}')
    report('Human vs synthetic nearest matches (top 5, IDs only):')
    report(review.nlargest(5,'cosine').round(4).to_string(index=False))
    (out/'summary.txt').write_text('\n'.join(lines),encoding='utf-8')


if __name__ == '__main__':
    src = ROOT/'data/raw/dataset_cleaned.csv'
    if sha256(src.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError('Input differs from EXP04. Check CSV SHA-256.')
    out = ROOT/'data/processed'/datetime.now().strftime('audit05_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print('Output:',out)
    audit(pd.read_csv(src,encoding='utf-8-sig'),out)
