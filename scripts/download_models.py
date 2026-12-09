"""Optional: save both Hugging Face models locally for offline runs.
usage: python scripts/download_models.py models/
then:  export INDOBERT_PATH=models/indobert-base-p1 SMSA_PATH=models/indobert-smsa"""
import sys, os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
out = sys.argv[1] if len(sys.argv) > 1 else 'models'
for hub, name in [('indobenchmark/indobert-base-p1', 'indobert-base-p1'), ('mdhugol/indonesia-bert-sentiment-classification', 'indobert-smsa')]:
    p = os.path.join(out, name); os.makedirs(p, exist_ok=True)
    AutoTokenizer.from_pretrained(hub).save_pretrained(p)
    AutoModelForSequenceClassification.from_pretrained(hub).save_pretrained(p)
    print('saved', hub, '->', p)
