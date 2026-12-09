#!/usr/bin/env bash
# Regenerate summary statistics and all figures from the stored fold results (a few seconds).
set -e
python src/summarize.py
python src/error_analysis.py
python src/analysis_topics.py
python src/figs_id.py
python src/figs_en.py
