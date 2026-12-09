# Sentiment Classification of el-Santri App Reviews with Fine-tuned IndoBERT

Code, data and results for the article
**“Klasifikasi Sentimen Ulasan Aplikasi el-Santri PP. Salafiyah Syafi'iyah Sukorejo Berbasis Deep Learning dengan Metode IndoBERT”**

> 🇮🇩 Ringkasan: repositori ini berisi dataset 443 ulasan aplikasi el-Santri berlabel emas (dua anotator + adjudikasi), kode fine-tuning IndoBERT dan delapan model pembanding, hasil validasi silang 5×5-fold, uji statistik, serta seluruh gambar artikel dalam versi Bahasa Indonesia (`figures/id`) dan Bahasa Inggris (`figures/en`).

## Key results (5 × stratified 5-fold CV, 25 test folds)

| Model | Accuracy | Macro-F1 [95% CI] | κ |
|---|---|---|---|
| **IndoBERT-FT** (indobert-base-p1, fine-tuned) | **0.899** | **0.825** [0.774, 0.876] | **0.784** |
| IndoBERT-SmSA-FT (fine-tuned from SmSA checkpoint) | 0.894 | 0.824 [0.768, 0.879] | 0.777 |
| IndoBERT embedding + SVM | 0.868 | 0.766 [0.692, 0.839] | 0.703 |
| TF-IDF + SVM | 0.863 | 0.761 [0.703, 0.820] | 0.698 |
| TF-IDF + LR | 0.855 | 0.760 [0.708, 0.813] | 0.693 |
| IndoBERT embedding + LR | 0.846 | 0.759 [0.694, 0.823] | 0.685 |
| IndoBERT-SmSA zero-shot | 0.831 | 0.738 [0.679, 0.797] | 0.661 |
| TF-IDF + Naïve Bayes | 0.849 | 0.737 [0.667, 0.808] | 0.660 |
| TF-IDF + Random Forest | 0.822 | 0.686 [0.624, 0.748] | 0.581 |

Confidence intervals and p-values use the corrected resampled t-test (Nadeau & Bengio, 2003) with Holm correction; see `results/summary.json` (`cmp`).

## Repository layout

```
data/
  elsantri_reviews_gold.csv   443 anonymised reviews, both annotators' labels, gold label
  README.md                  codebook + annotation guideline
src/
  paths.py                   central paths and model locations (env-var overridable)
  prep.py                    text cleaning + slang normalisation (102-entry dictionary)
  stats_utils.py             corrected resampled t-test, CI, Holm correction
  ft.py                      IndoBERT fine-tuning classifier (PyTorch / transformers)
  exp_cls.py                 all experiments (classical baselines + IndoBERT)
  summarize.py               aggregates folds -> results/summary.json
  error_analysis.py          majority-vote confusion matrices + error statistics
  analysis_topics.py         keyword-based topic analysis -> results/topics.json
  figs_id.py / figs_en.py    article figures (Indonesian / English labels)
scripts/
  run_all.sh                 full pipeline (≈ 15–20 h on a 2-thread CPU)
  download_models.py         optional: save the two Hugging Face models locally
results/                     per-fold metrics (*.csv), saved probabilities (*_preds.json),
                             summary.json, topics.json, error_cases.csv, logs/
figures/id, figures/en       Figures 1–7 at 300 dpi
```

## Setup

```bash
git clone <REPO_URL> && cd elsantri-indobert-sentiment
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Models are pulled from the Hugging Face Hub on first use:

* `indobenchmark/indobert-base-p1` (IndoBERT-FT, frozen embeddings)
* `mdhugol/indonesia-bert-sentiment-classification` (IndoBERT-SmSA; label map LABEL_0 = positive, LABEL_1 = neutral, LABEL_2 = negative)

For offline use run `python scripts/download_models.py models/` and set
`INDOBERT_PATH=models/indobert-base-p1` and `SMSA_PATH=models/indobert-smsa`.

## Reproducing the article

Run every command from the repository root.

```bash
# 1) classical baselines, frozen embeddings, zero-shot, learning curves (5 repetitions)
python src/exp_cls.py classic 0,1,2,3,4

# 2) fine-tuned IndoBERT (main runs: 5 repetitions x 5 folds)
python src/exp_cls.py bert IndoBERT-FT      0,1,2,3,4 0,1,2,3,4 ckpt=indobert-base-p1
python src/exp_cls.py bert IndoBERT-SmSA-FT 0,1,2,3,4 0,1,2,3,4 ckpt=indobert-smsa

# 3) sensitivity and learning curve (repetition 0 only)
python src/exp_cls.py bert lr2e-5  0 0,1,2,3,4 lr=2e-5
python src/exp_cls.py bert lr5e-5  0 0,1,2,3,4 lr=5e-5
python src/exp_cls.py bert ep5     0 0,1,2,3,4 epochs=5
python src/exp_cls.py bert frac25  0 0,1,2,3,4 frac=0.25
python src/exp_cls.py bert frac50  0 0,1,2,3,4 frac=0.5

# 4) aggregate, analyse, plot
python src/summarize.py && python src/error_analysis.py && python src/analysis_topics.py
python src/figs_id.py && python src/figs_en.py
```

`scripts/run_all.sh` runs the same sequence. Step 4 alone (a few seconds) regenerates
every number and figure from the stored fold results in `results/`.

**Note.** In the original run the main IndoBERT experiments were executed in two batches
(repetitions 0–1 and 2–4); the stored files keep that split (`*_r01_*`, `*_r234_*`).
Seeds are fixed per fold (`seed = 10·rep + fold`), but exact BERT scores can vary slightly
across hardware and library versions.

### Hyper-parameters (IndoBERT-FT)

AdamW, learning rate 3e-5, weight decay 0.01, batch size 16, 3 epochs, linear warm-up (10 %) then linear decay,
gradient clipping 1.0, max. sequence length 64, cross-entropy loss. Training ran on CPU (2 threads):
≈139 s per fold, ≈34 ms inference per review.

## Data statement

* **Source:** Google Play Console export of the el-Santri app (PP. Salafiyah Syafi'iyah Sukorejo), 2021–2026;
  1,029 ratings, of which 443 contain review text.
* **Anonymisation:** reviewer names, device information and reply texts were removed; each review has a synthetic `review_id`.
* **Annotation:** two final-year Information Technology students (native Indonesian speakers) labelled each review independently
  without seeing the star rating; disagreements (55 reviews) were adjudicated by the first author.
  Cohen κ = 0.746 (substantial). Guideline: [`data/README.md`](data/README.md).
* **Gold label distribution:** 303 positive (68.4 %), 69 neutral (15.6 %), 71 negative (16.0 %).

## License

* Code: MIT License (`LICENSE`).
* Data (`data/`) and figures (`figures/`): Creative Commons Attribution 4.0 International (CC BY 4.0).
  The review texts are user-generated content published on Google Play; please use them for research purposes only.

