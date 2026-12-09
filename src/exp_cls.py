"""Supervised sentiment classification of el-Santri reviews with human (gold) labels.
Repeated stratified 5-fold CV (rep r uses random_state 100+r, identical to the companion study's splits).
usage: python exp_cls.py classic <reps>
       python exp_cls.py bert <name> <reps> <folds> [key=value ...]   (name is a free label)
"""
import sys, json, time, re, warnings, numpy as np, pandas as pd
from paths import DATA, RES, FIG_ID, FIG_EN, INDOBERT, SMSA
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support, cohen_kappa_score
C = ['positive', 'neutral', 'negative']; C2I = {c: i for i, c in enumerate(C)}
d = pd.read_csv(DATA); texts = [re.sub(r'\s+', ' ', t).strip() for t in d.text]; y = d.label_gold.map(C2I).values; N = len(y)
def splits(rep): return list(StratifiedKFold(5, shuffle=True, random_state=100 + rep).split(np.zeros(N), y))
def row(model, rep, k, te, P, extra={}):
    p = P.argmax(1); pr, rc, f, _ = precision_recall_fscore_support(y[te], p, labels=[0, 1, 2], zero_division=0)
    r = dict(model=model, rep=rep, fold=k, f1=f1_score(y[te], p, average='macro'), acc=accuracy_score(y[te], p), kappa=cohen_kappa_score(y[te], p),
             wf1=f1_score(y[te], p, average='weighted'), **{f'p_{c}': pr[i] for i, c in enumerate(C)}, **{f'r_{c}': rc[i] for i, c in enumerate(C)},
             **{f'f1_{c}': f[i] for i, c in enumerate(C)}, **extra)
    return r, dict(model=model, rep=rep, fold=k, idx=te.tolist(), prob=np.round(P, 4).tolist())

mode = sys.argv[1]
rows, preds = [], []
if mode == 'classic':
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import ComplementNB
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier
    from prep import normalize
    REPS = [int(x) for x in sys.argv[2].split(',')]
    norm = [normalize(t) for t in texts]
    # frozen IndoBERT embeddings (mean pooling)
    import torch
    from transformers import AutoTokenizer, AutoModel
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(INDOBERT); em = AutoModel.from_pretrained(INDOBERT).eval()
    E = []
    with torch.no_grad():
        for i in range(0, N, 32):
            b = tok(texts[i:i + 32], padding=True, truncation=True, max_length=128, return_tensors='pt'); h = em(**b).last_hidden_state
            m = b['attention_mask'].unsqueeze(-1).float(); E.append(((h * m).sum(1) / m.sum(1)).numpy())
    E = np.vstack(E)
    # zero-shot IndoBERT-SmSA probabilities (stored in the data file)
    Q = d[['p_pos', 'p_neu', 'p_neg']].values
    def tfidf(tr, te):
        vw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); vc = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True)
        a = [norm[i] for i in tr]; b = [norm[i] for i in te]
        return hstack([vw.fit_transform(a), vc.fit_transform(a)]).tocsr(), hstack([vw.transform(b), vc.transform(b)]).tocsr()
    MODELS = {
        'TF-IDF + NB': lambda: ComplementNB(alpha=.5),
        'TF-IDF + SVM': lambda: CalibratedClassifierCV(LinearSVC(C=1.0, class_weight='balanced'), cv=3),
        'TF-IDF + LR': lambda: LogisticRegression(C=4, max_iter=3000, class_weight='balanced'),
        'TF-IDF + RF': lambda: RandomForestClassifier(500, class_weight='balanced_subsample', random_state=0, n_jobs=2),
        'Emb. IndoBERT + LR': lambda: LogisticRegression(C=1, max_iter=5000, class_weight='balanced'),
        'Emb. IndoBERT + SVM': lambda: CalibratedClassifierCV(LinearSVC(C=.5, class_weight='balanced'), cv=3),
    }
    for rep in REPS:
        for k, (tr, te) in enumerate(splits(rep)):
            r, p = row('IndoBERT-SmSA zero-shot', rep, k, te, Q[te]); rows.append(r); preds.append(p)
            Xtr, Xte = tfidf(tr, te)
            for name, mk in MODELS.items():
                t0 = time.time()
                if name.startswith('Emb'): m = mk().fit(E[tr], y[tr]); P = m.predict_proba(E[te])
                else: m = mk().fit(Xtr, y[tr]); P = m.predict_proba(Xte)
                r, p = row(name, rep, k, te, P, dict(sec=time.time() - t0)); rows.append(r); preds.append(p)
            # learning curve for classical baselines (stratified subsample of the training fold)
            for frac in (.25, .5, .75):
                rs = np.random.RandomState(1000 * rep + k)
                sub = np.concatenate([rs.choice(np.where(y[tr] == c)[0], max(2, int(round(frac * (y[tr] == c).sum()))), replace=False) for c in range(3)])
                trs = tr[sub]; Xa, Xb = tfidf(trs, te)
                P = MODELS['TF-IDF + SVM']().fit(Xa, y[trs]).predict_proba(Xb); r, _ = row(f'TF-IDF + SVM @{int(frac*100)}%', rep, k, te, P); rows.append(r)
                P = MODELS['Emb. IndoBERT + LR']().fit(E[trs], y[trs]).predict_proba(E[te]); r, _ = row(f'Emb. IndoBERT + LR @{int(frac*100)}%', rep, k, te, P); rows.append(r)
        print('rep', rep, 'done', flush=True)
    out = RES + '/classic'
else:
    from ft import IndoBERTFT
    name = sys.argv[2]; REPS = [int(x) for x in sys.argv[3].split(',')]; FOLDS = [int(x) for x in sys.argv[4].split(',')]
    kw = {}
    for a in sys.argv[5:]:
        k_, v = a.split('='); kw[k_] = v if k_ == 'ckpt' else (float(v) if '.' in v or 'e' in v else int(v))
    frac = kw.pop('frac', 1.0)
    for rep in REPS:
        for k, (tr, te) in enumerate(splits(rep)):
            if k not in FOLDS: continue
            if frac < 1:
                rs = np.random.RandomState(1000 * rep + k)
                tr = tr[np.concatenate([rs.choice(np.where(y[tr] == c)[0], int(round(frac * (y[tr] == c).sum())), replace=False) for c in range(3)])]
            m = IndoBERTFT(seed=10 * rep + k, **kw).fit([texts[i] for i in tr], y[tr])
            P = m.predict_proba([texts[i] for i in te])
            r, p = row(name, rep, k, te, P, dict(train_sec=m.train_sec, infer_sec=m.infer_sec, n_train=len(tr), loss_curve=json.dumps(m.loss_curve)))
            rows.append(r); preds.append(p)
            print(f'{name} rep{rep} fold{k} f1={r["f1"]:.3f} {m.train_sec:.0f}s', flush=True)
            pd.DataFrame(rows).to_csv(RES + f'/bert_{name}_r{"".join(map(str, REPS))}_f{"".join(map(str, FOLDS))}.csv', index=False)
            json.dump(preds, open(RES + f'/bert_{name}_r{"".join(map(str, REPS))}_f{"".join(map(str, FOLDS))}_preds.json', 'w'))
    out = None
if out:
    pd.DataFrame(rows).to_csv(out + '.csv', index=False); json.dump(preds, open(out + '_preds.json', 'w'))
    R = pd.DataFrame(rows); print(R[R.rep <= 1].groupby('model')[['f1', 'acc', 'f1_negative']].mean().round(3))
