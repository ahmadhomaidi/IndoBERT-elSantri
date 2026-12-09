"""Descriptive analysis for app managers: complaint/question topics by sentiment (gold labels), over time and app version."""
import re, json, pandas as pd, numpy as np
from paths import DATA, RES, FIG_ID, FIG_EN, INDOBERT, SMSA
d = pd.read_csv(DATA)
TOP = {
    'Login & akun': r'login|log in|masuk|akun|password|pasword|sandi|lupa',
    'Pendaftaran & aktivasi': r'daftar|regist|aktivasi|verifik|kode|otp',
    'Nomor HP & data santri': r'nomor|nomer|no hp|no\. hp|data (?:santri|anak)|(?:tidak|gak|ga|blm|belum|kok) (?:muncul|ada|terdaftar)',
    'Pembayaran & tagihan': r'bayar|pembayaran|tagihan|spp|utap|syahriah|transfer|saldo|top ?up|bank',
    'Kinerja & pembaruan': r'error|eror|lemot|lambat|loading|update|apdet|crash|keluar sendiri|berat',
    'Layanan admin': r'admin|respon|cs\b|layanan|wa\b|whatsapp',
}
for k, p in TOP.items(): d[k] = d.text.str.lower().str.contains(p, regex=True)
d['any'] = d[list(TOP)].any(axis=1)
tab = d.groupby('label_gold')[list(TOP) + ['any']].sum().T
d['year'] = pd.to_datetime(d.date).dt.year
yr = pd.crosstab(d.year, d.label_gold)
ver = d.app_version.fillna('–').astype(str)
d['ver_major'] = ver.str.extract(r'^(\d+\.\d+)')[0].fillna('tidak tercatat')
vv = pd.crosstab(d.ver_major, d.label_gold)
neg = d[d.label_gold == 'negative']
out = dict(topic_by_label=tab.to_dict(), year=yr.to_dict(), version=vv.to_dict(), n_neg=len(neg),
           neg_topic_share={k: float(neg[k].mean()) for k in TOP}, neg_star=neg.star.value_counts().sort_index().to_dict(),
           star_by_label=pd.crosstab(d.star, d.label_gold).to_dict(),
           len_by_label=d.assign(n=d.text.str.split().str.len()).groupby('label_gold').n.median().to_dict())
json.dump(out, open(RES + '/topics.json', 'w'), indent=1, default=int)
print(tab); print(yr); print(vv); print(out['neg_star']); print(out['len_by_label'])
