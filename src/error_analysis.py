"""Error analysis on majority-vote predictions (5 repetitions x 5 folds).
Adds `cm_maj` and `err` to results/summary.json and writes results/error_cases.csv.
The 18 illustrative examples (`examples` in summary.json) were picked manually from error_cases.csv and are kept as is."""
import json, numpy as np, pandas as pd
from paths import DATA, RES
S = json.load(open(RES + '/summary.json')); d = pd.read_csv(DATA)
C = ['positive', 'neutral', 'negative']; y = d.label_gold.map({c: i for i, c in enumerate(C)}).values
maj = lambda m: np.array([S['maj'][m][str(i)] for i in range(len(d))])
S['cm_maj'] = {}
for m in S['maj']:
    p = maj(m); cm = np.zeros((3, 3), int)
    for a, b in zip(y, p): cm[a, b] += 1
    S['cm_maj'][m] = cm.tolist()
ft, sv, zs = maj('IndoBERT-FT'), maj('TF-IDF + SVM'), maj('IndoBERT-SmSA zero-shot')
ok = ft == y; cmf = np.array(S['cm_maj']['IndoBERT-FT'])
# negative reviews that mention a technical/transaction topic (same keyword rules as analysis_topics.py)
TECH = r'login|log in|masuk|akun|password|pasword|sandi|lupa|nomor|nomer|no hp|no\. hp|data (?:santri|anak)|(?:tidak|gak|ga|blm|belum|kok) (?:muncul|ada|terdaftar)' \
       r'|bayar|pembayaran|tagihan|spp|utap|syahriah|transfer|saldo|top ?up|bank|error|eror|lemot|lambat|loading|update|apdet|crash|keluar sendiri|berat'
tech = (y == 2) & d.text.str.lower().str.contains(TECH, regex=True).values
dis = (d.gold_a1 != d.gold_a2).values
conf = ((d.gold_conf1.isin(['Yakin', 'confident'])) & (d.gold_conf2.isin(['Yakin', 'confident']))).values
short = (d.text.str.split().str.len() <= 3).values
S['err'] = dict(ft_err=int((~ok).sum()), sv_err=int((sv != y).sum()), zs_err=int((zs != y).sum()),
                both_err=int(((~ok) & (sv != y)).sum()), ft_only_right=int((ok & (sv != y)).sum()), sv_only_right=int(((~ok) & (sv == y)).sum()),
                neg_tech=int(tech.sum()), neg_tech_rec_ft=float((ft == 2)[tech].mean()), neg_tech_rec_sv=float((sv == 2)[tech].mean()), neg_tech_rec_zs=float((zs == 2)[tech].mean()),
                neg_as_neu_ft=int(cmf[2, 1]), neu_as_neg_ft=int(cmf[1, 2]), neu_as_pos_ft=int(cmf[1, 0]), pos_as_neu_ft=int(cmf[0, 1]),
                acc_ft_dis=float(ok[dis].mean()), acc_ft_agree=float(ok[~dis].mean()), n_dis=int(dis.sum()),
                acc_ft_conf=float(ok[conf].mean()), acc_ft_unconf=float(ok[~conf].mean()),
                acc_ft_short=float(ok[short].mean()), n_short=int(short.sum()), acc_ft_long=float(ok[~short].mean()))
import os
if os.path.exists(RES + '/error_examples.json'): S['examples'] = json.load(open(RES + '/error_examples.json'))
json.dump(S, open(RES + '/summary.json', 'w'), indent=1, default=float)
cat = np.where(~ok, 'ft_wrong', np.where((sv != y) & (zs != y), 'ft_right_others_wrong', ''))
E = d.assign(pred_ft=[C[i] for i in ft], pred_svm=[C[i] for i in sv], pred_zeroshot=[C[i] for i in zs], category=cat)
E[E.category != ''][['review_id', 'category', 'star', 'text', 'label_gold', 'pred_ft', 'pred_svm', 'pred_zeroshot']].to_csv(RES + '/error_cases.csv', index=False)
print(S['err'])
