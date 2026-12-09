"""Figures for the RESTI article (English labels, 300 dpi)."""
import json, glob, numpy as np, pandas as pd
from paths import DATA, RES, FIG_ID, FIG_EN, INDOBERT, SMSA
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.titlesize': 9, 'legend.fontsize': 7.5})
BLUE, ORANGE, AQUA, GRAY, INK, PURPLE = '#2a78d6', '#eb6834', '#1baf7a', '#8c8b86', '#0b0b0b', '#7a5cc7'
SEQ = LinearSegmentedColormap.from_list('seq', ['#f3f7fd', '#a9c8f0', BLUE, '#174a8a'])
GRID = dict(color='#e6e5e0', lw=.6)
save = lambda f, n: (f.savefig(FIG_EN + '/' + n, dpi=300, bbox_inches='tight'), plt.close(f))
d = pd.read_csv(DATA); S = json.load(open(RES + '/summary.json'))
LBL = {'positive': 'Positive', 'neutral': 'Neutral', 'negative': 'Negative'}; ORD = ['positive', 'neutral', 'negative']
CC = {'positive': BLUE, 'neutral': GRAY, 'negative': ORANGE}

# ---------- Gambar 1: alur penelitian
fig, ax = plt.subplots(figsize=(7.1, 2.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis('off')
def box(x, y, w, h, t, fc='white', ec='#52514e', fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=0.8', fc=fc, ec=ec, lw=1)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs)
def arr(x1, y1, x2, y2): ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color='#52514e', lw=1))
S1 = [(0, 'Google Play\nConsole export\n(1,029 reviews)'), (16.5, 'Filtering & parsing\n(443 reviews\nwith text)'), (33, 'Manual annotation\n2 annotators +\nadjudication'),
      (49.5, 'Preprocessing\n(cleaning, slang\nnormalization)'), (66, 'Fine-tuning\nIndoBERT &\nbaselines (5×5 CV)'), (82.5, 'Evaluation:\nmacro-F1, statistical\ntests, errors')]
for i, (x, t) in enumerate(S1):
    box(x + .5, 11, 15, 12, t, fc='#eaf2fc' if i == 4 else 'white', ec=BLUE if i == 4 else '#52514e', fs=6.6)
    if i: arr(x - .3, 17, x + .5, 17)
ax.text(50, 4.5, 'Models: TF-IDF + NB/SVM/LR/RF · IndoBERT embedding + LR/SVM · IndoBERT-SmSA zero-shot · IndoBERT-FT · IndoBERT-SmSA-FT', ha='center', fontsize=7, color='#52514e')
save(fig, 'fig1_workflow.png')

# ---------- Gambar 2: arsitektur fine-tuning IndoBERT
fig, ax = plt.subplots(figsize=(3.45, 3.0)); ax.set_xlim(0, 50); ax.set_ylim(0, 44); ax.axis('off')
toks = ['[CLS]', 'kok', 'gak', 'bisa', 'login', '[SEP]']
for i, t in enumerate(toks):
    x = 3 + i * 7.5; box(x, 1, 6.5, 4, t, fs=6.5); arr(x + 3.25, 5.2, x + 3.25, 8)
box(2.5, 8.2, 45, 4.5, 'Token + position + segment embedding (vocab 50k, d = 768)', fs=6.5)
box(2.5, 14.5, 45, 10, '12-layer Transformer encoder\n(12 attention heads, d = 768, ≈124M parameters)\nindobenchmark/indobert-base-p1', fc='#eaf2fc', ec=BLUE, fs=6.5)
arr(25, 12.9, 25, 14.3); arr(6, 24.7, 6, 28)
box(1.5, 28.2, 15, 4, 'h[CLS] (768)', fs=6.5); arr(9, 32.4, 9, 34.2)
box(1.5, 34.4, 24, 4, 'Dropout + Linear (768 → 3)', fs=6.5); arr(13.5, 38.6, 13.5, 39.6)
box(1.5, 39.8, 33, 3.6, 'Softmax: P(positive, neutral, negative)', fs=6.5)
ax.text(36, 29.5, 'all weights fine-tuned\nwith cross-entropy,\nAdamW lr 3e-5, 3 epochs', fontsize=6.3, color='#52514e', ha='center')
save(fig, 'fig2_architecture.png')

# ---------- Gambar 3: karakteristik data
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.1), gridspec_kw=dict(width_ratios=[1, 1.25, 1.1], wspace=.42))
ax = axs[0]; v = [int((d.label_gold == k).sum()) for k in ORD]
b = ax.bar([LBL[k] for k in ORD], v, color=[CC[k] for k in ORD], width=.6); ax.bar_label(b, fontsize=7, padding=1)
ax.set_ylabel('Number of reviews'); ax.set_title('(a) Gold-label distribution'); ax.grid(axis='y', **GRID); ax.set_axisbelow(True)
ax = axs[1]; ct = pd.crosstab(d.star, d.label_gold).reindex(columns=ORD).fillna(0); bot = np.zeros(5)
for k in ORD: ax.bar(ct.index, ct[k], bottom=bot, color=CC[k], width=.65, label=LBL[k]); bot += ct[k].values
ax.set_xlabel('Star rating'); ax.set_xticks([1, 2, 3, 4, 5]); ax.set_title('(b) Gold label by rating'); ax.legend(frameon=False, fontsize=6.5, loc='upper left'); ax.grid(axis='y', **GRID); ax.set_axisbelow(True)
ax = axs[2]; L = d.text.str.split().str.len()
bp = ax.boxplot([L[d.label_gold == k].clip(upper=60) for k in ORD], widths=.5, patch_artist=True, showfliers=False, medianprops=dict(color=INK))
for p, k in zip(bp['boxes'], ORD): p.set_facecolor(CC[k]); p.set_alpha(.75)
ax.set_xticks([1, 2, 3]); ax.set_xticklabels([LBL[k] for k in ORD]); ax.set_ylabel('Number of words'); ax.set_title('(c) Review length'); ax.grid(axis='y', **GRID)
save(fig, 'fig3_data.png')

# ---------- Gambar 4: perbandingan model (macro-F1 + CI) dan F1 per kelas
MAIN = ['TF-IDF + RF', 'TF-IDF + NB', 'IndoBERT-SmSA zero-shot', 'TF-IDF + SVM', 'TF-IDF + LR', 'Emb. IndoBERT + LR', 'Emb. IndoBERT + SVM', 'IndoBERT-SmSA-FT', 'IndoBERT-FT'][::-1]
NM = {'Emb. IndoBERT + LR': 'IndoBERT embedding + LR', 'Emb. IndoBERT + SVM': 'IndoBERT embedding + SVM'}
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=.6))
ax = axs[0]; yy = np.arange(len(MAIN))
for i, m in enumerate(MAIN):
    s = S['main'][m]; c = BLUE if 'FT' in m else (GRAY if 'zero' in m else AQUA if 'Emb' in m else ORANGE)
    ax.errorbar(s['f1'], i, xerr=[[s['f1'] - s['lo']], [s['hi'] - s['f1']]], fmt='o', color=c, ms=5, elinewidth=1.1, capsize=2)
    ax.text(s['hi'] + .006, i, f"{s['f1']:.3f}", va='center', fontsize=6.8)
ax.set_yticks(yy); ax.set_yticklabels([NM.get(m, m) for m in MAIN], fontsize=7); ax.set_xlabel('Macro-F1 (mean, 95% CI)'); ax.set_xlim(.58, .93)
ax.grid(axis='x', **GRID); ax.set_title('(a) Overall performance'); ax.invert_yaxis()
ax = axs[1]; M = np.array([[S['main'][m][f'f1_{k}'] for k in ORD] for m in MAIN])
ax.imshow(M, cmap=SEQ, vmin=.4, vmax=1, aspect='auto')
for i in range(len(MAIN)):
    for j in range(3): ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=6.8, color='white' if M[i, j] > .82 else INK)
ax.set_xticks(range(3)); ax.set_xticklabels([LBL[k] for k in ORD]); ax.set_yticks(yy); ax.set_yticklabels([]); ax.set_title('(b) Per-class F1')
for s_ in ax.spines.values(): s_.set_visible(False)
ax.tick_params(length=0)
save(fig, 'fig4_comparison.png')

# ---------- Gambar 5: matriks konfusi gabungan
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.25), gridspec_kw=dict(wspace=.5))
for ax, m, t in zip(axs, ['IndoBERT-SmSA zero-shot', 'TF-IDF + SVM', 'IndoBERT-FT'], ['(a) IndoBERT-SmSA zero-shot', '(b) TF-IDF + SVM', '(c) IndoBERT-FT']):
    cm = np.array(S['cm_maj'][m]); n = cm / cm.sum(1, keepdims=True)
    ax.imshow(n, cmap=SEQ, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3): ax.text(j, i, f'{cm[i, j]}\n({100 * n[i, j]:.0f}%)', ha='center', va='center', fontsize=6.6, color='white' if n[i, j] > .55 else INK)
    ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(['Pos', 'Neu', 'Neg']); ax.set_yticklabels(['Pos', 'Neu', 'Neg'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('Gold label'); ax.set_title(t, fontsize=8.5)
    for s_ in ax.spines.values(): s_.set_visible(False)
    ax.tick_params(length=0)
save(fig, 'fig5_confusion.png')

# ---------- Gambar 6: kurva belajar & sensitivitas
R = pd.concat([pd.read_csv(f) for f in glob.glob(RES + '/bert_*.csv')] + [pd.read_csv(RES + '/classic.csv')], ignore_index=True); R0 = R[R.rep == 0]
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.2), gridspec_kw=dict(wspace=.45))
ax = axs[0]; xs = [25, 50, 75, 100]
def mm(m): g = R0[R0.model == m]; return g.f1.mean(), g.f1.std(ddof=1)
for lab, ms, c in [('IndoBERT-FT', ['frac25', 'frac50', None, 'IndoBERT-FT'], BLUE), ('TF-IDF + SVM', ['TF-IDF + SVM @25%', 'TF-IDF + SVM @50%', 'TF-IDF + SVM @75%', 'TF-IDF + SVM'], ORANGE)]:
    pts = [(x, *mm(m)) for x, m in zip(xs, ms) if m]
    ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], marker='o', color=c, ms=4, lw=1.4, capsize=2, label=lab)
ax.set_xlabel('Training data used (%)'); ax.set_ylabel('Macro-F1'); ax.set_xticks(xs); ax.set_title('(a) Learning curve'); ax.grid(**GRID); ax.legend(frameon=False, fontsize=6.5)
ax = axs[1]; cf = [('lr 2e-5', 'lr2e-5'), ('lr 3e-5\n(default)', 'IndoBERT-FT'), ('lr 5e-5', 'lr5e-5'), ('5 epochs', 'ep5')]
v = [mm(m) for _, m in cf]
ax.bar(range(4), [a for a, _ in v], yerr=[b for _, b in v], color=[GRAY, BLUE, GRAY, GRAY], width=.6, capsize=2)
for i, (a, _) in enumerate(v): ax.text(i, .62, f'{a:.3f}', ha='center', fontsize=6.6, color='white')
ax.set_xticks(range(4)); ax.set_xticklabels([c for c, _ in cf], fontsize=6.5); ax.set_ylim(.6, .9); ax.set_ylabel('Macro-F1'); ax.set_title('(b) Hyperparameter sensitivity'); ax.grid(axis='y', **GRID); ax.set_axisbelow(True)
ax = axs[2]
for m, c, lab in [('IndoBERT-FT', BLUE, '3 epochs'), ('ep5', PURPLE, '5 epochs')]:
    curves = np.array([json.loads(s) for s in R0[R0.model == m].loss_curve])
    ax.plot(range(1, curves.shape[1] + 1), curves.mean(0), marker='o', ms=3.5, color=c, label=lab)
ax.set_xlabel('Epoch'); ax.set_ylabel('Training loss'); ax.set_title('(c) Loss curve'); ax.grid(**GRID); ax.legend(frameon=False, fontsize=6.5)
save(fig, 'fig6_curves.png')

# ---------- Gambar 7: topik keluhan/pertanyaan dan tren
T = json.load(open(RES + '/topics.json'))
tb = pd.DataFrame(T['topic_by_label']).drop(index='any', errors='ignore').rename(index={'Login & akun': 'Login & account', 'Pendaftaran & aktivasi': 'Registration & activation', 'Nomor HP & data santri': 'Phone number & student data', 'Pembayaran & tagihan': 'Payment & billing', 'Kinerja & pembaruan': 'Performance & updates', 'Layanan admin': 'Admin service'})
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.4), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=.55))
ax = axs[0]; tb = tb.sort_values('negative'); yy = np.arange(len(tb)); h = .27
for j, k in enumerate(ORD): ax.barh(yy + (1 - j) * h, tb[k], h * .95, color=CC[k], label=LBL[k])
ax.set_yticks(yy); ax.set_yticklabels(tb.index, fontsize=7); ax.set_xlabel('Number of reviews (gold labels)'); ax.set_title('(a) Review topics by sentiment'); ax.legend(frameon=False, fontsize=6.5, loc='lower right'); ax.grid(axis='x', **GRID)
ax = axs[1]; yr = pd.DataFrame(T['year']).sort_index(); yr.index = yr.index.astype(int)
p = yr.div(yr.sum(axis=1), axis=0); bot = np.zeros(len(p))
for k in ORD: ax.bar(p.index, p[k], bottom=bot, color=CC[k], width=.65, label=LBL[k]); bot += p[k].values
for x, n in zip(yr.index, yr.sum(axis=1)): ax.text(x, 1.02, f'n={n}', ha='center', fontsize=6)
ax.set_ylim(0, 1.1); ax.set_xticks(list(yr.index)); ax.set_ylabel('Proportion'); ax.set_title('(b) Sentiment composition by year')
save(fig, 'fig7_topics.png')
print('ok')
