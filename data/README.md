# Data: `elsantri_reviews_gold.csv`

443 Google Play reviews (with text) of the el-Santri app, PP. Salafiyah Syafi'iyah Sukorejo, May 2021 – 2026.

## Columns

| Column | Description |
|---|---|
| `review_id` | Synthetic ID (R000–R442) |
| `date` | Review timestamp (UTC, ISO 8601) |
| `app_version` | App version reported by Google Play (empty if not recorded) |
| `star` | Star rating, 1–5 |
| `text` | Review text (original, uncleaned) |
| `p_pos`, `p_neu`, `p_neg` | Class probabilities of IndoBERT-SmSA (`mdhugol/indonesia-bert-sentiment-classification`) without training — used for the zero-shot baseline |
| `label_indobert`, `conf_indobert` | Argmax label and its probability from the same zero-shot model |
| `label_star` | Rule-based label from rating (4–5 positive, 3 neutral, 1–2 negative); not used for training |
| `gold_a1`, `gold_a2` | Labels of annotator 1 and annotator 2 |
| `gold_conf1`, `gold_conf2` | Annotator confidence: `confident` / `unsure` |
| `label_gold` | Final gold label (agreement, or adjudication by the first author) — **target variable** |

## Annotation guideline (summary)

Annotators saw **only the review text** (star rating and the other annotator's label hidden).

* **positive** – praise, satisfaction, gratitude, prayers or good wishes (e.g. *“Sangat membantu”*, *“Semoga bermanfaat untuk ummat”*).
* **negative** – complaints about malfunctions, failed features, disappointment or criticism, **including complaints phrased as questions**
  (e.g. *“kok gak bisa login?”*).
* **neutral** – questions, information requests or suggestions with neither complaint nor praise.
* Mixed reviews: label by the dominant clause. Very short or ambiguous reviews: neutral and mark `unsure`.
* Each annotator also records a confidence level (confident / unsure).

Agreement: Cohen κ = 0.746, raw agreement 87.6 %; per-class κ 0.830 (positive), 0.653 (neutral), 0.709 (negative).
The 55 disagreements were adjudicated by the first author using the same guideline.
Most disagreements were neutral vs. negative (20; technical complaints written as questions) and positive vs. neutral (18; one-word praise such as *“Mantap”*).
