"""Central paths. Override with environment variables if needed."""
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA = os.environ.get('ELSANTRI_DATA', os.path.join(ROOT, 'data', 'elsantri_reviews_gold.csv'))
RES = os.environ.get('ELSANTRI_RESULTS', os.path.join(ROOT, 'results'))
FIG_ID = os.path.join(ROOT, 'figures', 'id')
FIG_EN = os.path.join(ROOT, 'figures', 'en')
# Hugging Face model IDs or local folders (set INDOBERT_PATH / SMSA_PATH to use offline copies)
INDOBERT = os.environ.get('INDOBERT_PATH', 'indobenchmark/indobert-base-p1')
SMSA = os.environ.get('SMSA_PATH', 'mdhugol/indonesia-bert-sentiment-classification')
os.makedirs(RES, exist_ok=True); os.makedirs(FIG_ID, exist_ok=True); os.makedirs(FIG_EN, exist_ok=True)
