import json, glob, numpy as np, pandas as pd
from paths import DATA, RES, FIG_ID, FIG_EN, INDOBERT, SMSA
from stats_utils import corrected_ci, corrected_ttest, holm
R = pd.concat([pd.read_csv(f) for f in glob.glob(RES + '/bert_*.csv')] + [pd.read_csv(RES + '/classic.csv')], ignore_index=True)
C = ['positive', 'neutral', 'negative']
MAIN = ['TF-IDF + NB', 'TF-IDF + SVM', 'TF-IDF + LR', 'TF-IDF + RF', 'Emb. IndoBERT + LR', 'Emb. IndoBERT + SVM', 'IndoBERT-SmSA zero-shot', 'IndoBERT-FT', 'IndoBERT-SmSA-FT']
M = R[R.model.isin(MAIN)]
out = {'main': {}, 'cmp': {}, 'sens': {}, 'lc': {}, 'time': {}}
for mo, g in M.groupby('model'):
    g = g.sort_values(['rep', 'fold']); m, lo, hi = corrected_ci(g.f1.values)
    out['main'][mo] = dict(f1=m, lo=lo, hi=hi, sd=g.f1.std(ddof=1), acc=g.acc.mean(), kappa=g.kappa.mean(), wf1=g.wf1.mean(),
                           **{f'{a}_{c}': g[f'{a}_{c}'].mean() for a in ('p', 'r', 'f1') for c in C})
ref = M[M.model == 'IndoBERT-FT'].set_index(['rep', 'fold']).f1
cm = []
for mo in MAIN:
    if mo == 'IndoBERT-FT': continue
    o = M[M.model == mo].set_index(['rep', 'fold']).f1; j = ref.index.intersection(o.index); dd = (ref[j] - o[j]).values
    m, (lo, hi), p = corrected_ttest(dd); cm.append(dict(model=mo, diff=m, lo=lo, hi=hi, p=p, wins=int((dd > 0).sum()), J=len(dd), dz=m / dd.std(ddof=1) if dd.std(ddof=1) > 0 else 0))
ph = holm([c['p'] for c in cm])
for c, q in zip(cm, ph): c['p_holm'] = q; out['cmp'][c['model']] = c
# sensitivity (rep 0 only, compared with IndoBERT-FT rep 0)
R0 = R[R.rep == 0]
for mo in ['IndoBERT-FT', 'lr2e-5', 'lr5e-5', 'ep5', 'frac25', 'frac50', 'TF-IDF + SVM', 'TF-IDF + SVM @25%', 'TF-IDF + SVM @50%', 'TF-IDF + SVM @75%', 'IndoBERT-SmSA-FT']:
    g = R0[R0.model == mo]
    if len(g): out['sens'][mo] = dict(f1=g.f1.mean(), sd=g.f1.std(ddof=1), acc=g.acc.mean(), n=len(g), f1_neg=g.f1_negative.mean(), f1_neu=g.f1_neutral.mean(),
                                    train_sec=g.train_sec.mean() if 'train_sec' in g and g.train_sec.notna().any() else None)
B = R[R.model.isin(['IndoBERT-FT', 'IndoBERT-SmSA-FT'])]
out['time'] = dict(train_sec=B.train_sec.mean(), infer_sec_per_fold=B.infer_sec.mean(), n_test=89)
# pooled confusion matrices (rep 0 and 1) from saved probabilities
y = pd.read_csv(DATA).label_gold.map({c: i for i, c in enumerate(C)}).values
def pooled(model):
    P = []
    for f in glob.glob(RES + '/*preds.json'):
        P += [r for r in json.load(open(f)) if r['model'] == model]
    cmx = np.zeros((3, 3), int); votes = {}
    for r in P:
        p = np.argmax(r['prob'], 1)
        for i, pp in zip(r['idx'], p): cmx[y[i], pp] += 1; votes.setdefault(i, []).append(pp)
    maj = {i: int(np.bincount(v, minlength=3).argmax()) for i, v in votes.items()}
    return cmx, maj
out['cm'] = {}; out['maj'] = {}
for mo in ['IndoBERT-FT', 'IndoBERT-SmSA-FT', 'TF-IDF + SVM', 'IndoBERT-SmSA zero-shot', 'Emb. IndoBERT + SVM']:
    cmx, maj = pooled(mo); out['cm'][mo] = cmx.tolist(); out['maj'][mo] = maj
json.dump(out, open(RES + '/summary.json', 'w'), indent=1, default=float)
for k, v in out['main'].items(): print(f"{k:26s} {v['f1']:.3f} [{v['lo']:.3f},{v['hi']:.3f}] acc {v['acc']:.3f} k {v['kappa']:.3f} F1 pos/neu/neg {v['f1_positive']:.3f}/{v['f1_neutral']:.3f}/{v['f1_negative']:.3f}")
for k, v in out['cmp'].items(): print(f"vs {k:24s} {100*v['diff']:+.1f} [{100*v['lo']:+.1f},{100*v['hi']:+.1f}] p={v['p']:.4f} holm={v['p_holm']:.4f} wins {v['wins']}/{v['J']}")
for k, v in out['sens'].items(): print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
print(out['time'])
