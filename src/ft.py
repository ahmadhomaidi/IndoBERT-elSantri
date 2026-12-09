"""IndoBERT fine-tuning classifier (hard labels, cross-entropy, AdamW + linear warm-up/decay)."""
import os, time, torch, numpy as np, random
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()
torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 2)))
from paths import INDOBERT, SMSA
MODELS = {'indobert-base-p1': INDOBERT, 'indobert-smsa': SMSA}
_TOK = {}

class IndoBERTFT:
    def __init__(self, ckpt='indobert-base-p1', epochs=3, bs=16, lr=3e-5, max_len=64, wd=.01, warmup=.1, seed=0):
        self.__dict__.update(locals()); del self.__dict__['self']
        p = MODELS[ckpt]
        if p not in _TOK: _TOK[p] = AutoTokenizer.from_pretrained(p)
        self.tok = _TOK[p]; self.path = p
    def _enc(self, tt): return self.tok(list(tt), padding=True, truncation=True, max_length=self.max_len, return_tensors='pt')
    def fit(self, texts, y):
        torch.manual_seed(self.seed); random.seed(self.seed); np.random.seed(self.seed)
        t0 = time.time()
        self.m = AutoModelForSequenceClassification.from_pretrained(self.path, num_labels=3)
        n = len(texts); steps = self.epochs * ((n + self.bs - 1) // self.bs)
        opt = torch.optim.AdamW(self.m.parameters(), lr=self.lr, weight_decay=self.wd)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / (self.warmup * steps)) * max(0., 1 - s / steps))
        Y = torch.tensor(np.asarray(y), dtype=torch.long); rs = np.random.RandomState(self.seed); self.m.train()
        self.loss_curve = []
        for ep in range(self.epochs):
            idx = rs.permutation(n); tot = 0
            for i in range(0, n, self.bs):
                b = idx[i:i + self.bs]
                loss = torch.nn.functional.cross_entropy(self.m(**self._enc([texts[j] for j in b])).logits, Y[b])
                loss.backward(); torch.nn.utils.clip_grad_norm_(self.m.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad(); tot += loss.item() * len(b)
            self.loss_curve.append(tot / n)
        self.m.eval(); self.train_sec = time.time() - t0; return self
    def predict_proba(self, texts):
        out = []; t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                out.append(torch.softmax(self.m(**self._enc(texts[i:i + 64])).logits, -1).numpy())
        self.infer_sec = time.time() - t0
        return np.vstack(out)
