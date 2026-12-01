"""Classifiers trained on the sampled labels.

Both models share one interface:
  new_model = model.fit(texts, y)   # returns a trained copy; `model` itself stays untrained
  p = new_model.proba(texts)        # probability of the positive class, shape (n,)

BERT     the classifier used by the original LTS (retrained every round; needs a GPU to be fast)
LogReg   logistic regression on sentence embeddings (seconds on a CPU; for debugging and quick runs)

Part 6: BERT can be trained with an imbalance-aware loss (--loss):
  ce       weighted cross-entropy, weights 0.2/0.8 when negatives outnumber positives 2:1 (original)
  focal    focal loss (Lin et al., ICCV 2017): -a_t (1 - p_t)^gamma log p_t; down-weights easy examples
  asl      asymmetric loss (Ridnik et al., ICCV 2021): no focusing on positives, strong focusing plus a
           probability margin on negatives, so the many easy negatives contribute little
  supcon   weighted cross-entropy + supervised contrastive loss (Khosla et al., NeurIPS 2020) on the
           [CLS] embedding; batches get at least 2 positives so positive pairs exist

Check the losses on your machine with:  python model.py --selftest
"""
import copy
import numpy as np

LOSSES = ["ce", "focal", "asl", "supcon"]


# ---------------- Part 6: loss functions (torch) ----------------
def focal_loss(logits, y, gamma=2.0, alpha=0.75):
    """alpha weights the positive class, 1 - alpha the negative class."""
    import torch
    logp_t = torch.log_softmax(logits, -1).gather(1, y[:, None]).squeeze(1)
    a_t = torch.where(y == 1, torch.full_like(logp_t, alpha), torch.full_like(logp_t, 1 - alpha))
    return (-a_t * (1 - logp_t.exp()) ** gamma * logp_t).mean()


def asymmetric_loss(logits, y, gamma_pos=0.0, gamma_neg=4.0, clip=0.05, eps=1e-8):
    import torch
    p = torch.softmax(logits, -1)[:, 1]                 # P(positive); equals sigmoid(l1 - l0)
    p_shift = (p - clip).clamp(min=0)                   # negatives with P(pos) < clip are ignored
    loss_pos = (1 - p) ** gamma_pos * torch.log(p.clamp(min=eps))
    loss_neg = p_shift ** gamma_neg * torch.log((1 - p_shift).clamp(min=eps))
    y = y.float()
    return -(y * loss_pos + (1 - y) * loss_neg).mean()


def supcon_loss(z, y, temp=0.1):
    """Supervised contrastive loss over one batch of embeddings z (B, d)."""
    import torch
    z = torch.nn.functional.normalize(z, dim=1)
    sim = z @ z.T / temp
    self_mask = torch.eye(len(y), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (y[:, None] == y[None, :]) & ~self_mask
    n_pos = pos.sum(1)
    valid = n_pos > 0
    if not valid.any():
        return z.sum() * 0
    return (-(log_prob * pos).sum(1)[valid] / n_pos[valid]).mean()


class BERT:
    def __init__(self, corpus=None, name="bert-base-uncased", epochs=3, max_len=256, lr=2e-5, batch=16, seed=0,
                 loss="ce", gamma=2.0, alpha=0.75, gamma_neg=4.0, clip=0.05, supcon_weight=0.5, supcon_temp=0.1):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        if loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}")
        torch.manual_seed(seed)
        self.torch, self.epochs, self.max_len, self.lr, self.batch, self.seed = torch, epochs, max_len, lr, batch, seed
        self.loss, self.gamma, self.alpha, self.gamma_neg, self.clip = loss, gamma, alpha, gamma_neg, clip
        self.supcon_weight, self.supcon_temp = supcon_weight, supcon_temp
        self.tokenize = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
        self.dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    def _inputs(self, texts):
        return self.tokenize(texts, truncation=True, max_length=self.max_len, padding=True, return_tensors="pt").to(self.dev)

    def fit(self, texts, y):
        torch = self.torch
        new = copy.copy(self)
        new.model = copy.deepcopy(self.model).to(self.dev).train()
        y = torch.tensor(np.asarray(y), dtype=torch.long)
        n_pos = int(y.sum())
        unbalanced = n_pos == 0 or (len(y) - n_pos) / n_pos >= 2
        ce = torch.nn.CrossEntropyLoss(weight=torch.tensor([0.2, 0.8], device=self.dev) if unbalanced else None)
        optimizer = torch.optim.AdamW(new.model.parameters(), lr=self.lr)
        texts = list(texts)
        rng = np.random.default_rng(self.seed)
        pos_idx = np.flatnonzero(y.numpy() == 1)
        for _ in range(self.epochs):
            order = rng.permutation(len(texts))
            for start in range(0, len(texts), self.batch):
                idx = order[start:start + self.batch]
                if self.loss == "supcon" and len(pos_idx) >= 2 and np.isin(idx, pos_idx).sum() < 2:
                    idx = np.r_[idx, rng.choice(pos_idx, 2, replace=False)]   # give the batch positive pairs
                out = new.model(**self._inputs([texts[i] for i in idx]), output_hidden_states=self.loss == "supcon")
                yb = y[idx].to(self.dev)
                if self.loss == "focal":
                    loss = focal_loss(out.logits, yb, self.gamma, self.alpha)
                elif self.loss == "asl":
                    loss = asymmetric_loss(out.logits, yb, gamma_neg=self.gamma_neg, clip=self.clip)
                elif self.loss == "supcon":
                    cls = out.hidden_states[-1][:, 0]
                    loss = ce(out.logits, yb) + self.supcon_weight * supcon_loss(cls, yb, self.supcon_temp)
                else:
                    loss = ce(out.logits, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        new.model.eval()
        return new

    def proba(self, texts, batch=64):
        torch = self.torch
        texts = [str(t) for t in texts]
        out = []
        with torch.no_grad():
            for start in range(0, len(texts), batch):
                logits = self.model(**self._inputs(texts[start:start + batch])).logits
                out.append(torch.softmax(logits, -1)[:, 1].float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


class LogReg:
    def __init__(self, encoder, lookup=None, C=1.0, seed=0):
        """encoder: features.Encoder; lookup: dict text -> embedding (precomputed, avoids re-encoding)."""
        self.encoder, self.lookup, self.C, self.seed = encoder, lookup if lookup is not None else {}, C, seed
        self.clf, self.const = None, 0.0

    def _emb(self, texts):
        texts = [str(t) for t in texts]
        missing = [t for t in dict.fromkeys(texts) if t not in self.lookup]
        if missing:
            for t, v in zip(missing, self.encoder.encode(missing)):
                self.lookup[t] = v
        return np.stack([self.lookup[t] for t in texts]) if texts else np.zeros((0, 1))

    def fit(self, texts, y):
        from sklearn.linear_model import LogisticRegression
        new = copy.copy(self)
        y = np.asarray(y, int)
        if len(np.unique(y)) < 2:          # only one class labeled so far
            new.clf, new.const = None, float(y.mean()) if len(y) else 0.0
            return new
        new.clf = LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000, random_state=self.seed)
        new.clf.fit(self._emb(texts), y)
        return new

    def proba(self, texts):
        texts = list(texts)
        if self.clf is None:
            return np.full(len(texts), self.const)
        return self.clf.predict_proba(self._emb(texts))[:, 1]


# ---------------- self-test (run on a machine with torch) ----------------
def _selftest():
    import torch
    torch.manual_seed(0)
    logits, y = torch.randn(64, 2, requires_grad=True), torch.randint(0, 2, (64,))
    ce = torch.nn.functional.cross_entropy(logits, y)
    checks = {
        "focal(gamma=0, alpha=0.5) == 0.5 * CE": torch.allclose(focal_loss(logits, y, 0.0, 0.5), 0.5 * ce, atol=1e-6),
        "asl(gamma=0, clip=0) == CE": torch.allclose(asymmetric_loss(logits, y, 0.0, 0.0, 0.0), ce, atol=1e-5),
        "focal(gamma=2) < CE (easy examples down-weighted)": bool(focal_loss(logits, y, 2.0, 0.5) < 0.5 * ce),
    }
    z_good = torch.randn(64, 8) * 0.1 + y[:, None].float() * 3     # classes well separated
    z_rand = torch.randn(64, 8)
    checks["supcon lower for separated classes"] = bool(supcon_loss(z_good, y) < supcon_loss(z_rand, y))
    for name, fn in [("focal", lambda: focal_loss(logits, y)), ("asl", lambda: asymmetric_loss(logits, y)),
                     ("supcon", lambda: supcon_loss(logits, y))]:
        logits.grad = None
        v = fn()
        v.backward()
        checks[f"{name}: finite value and gradient"] = bool(torch.isfinite(v) and torch.isfinite(logits.grad).all())
    for k, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + k)
    texts = [f"crude oil prices rise {i}" for i in range(8)] + [f"the team won the match {i}" for i in range(24)]
    labels = [1] * 8 + [0] * 24
    for loss in LOSSES:
        m = BERT(name="prajjwal1/bert-tiny", epochs=1, max_len=32, batch=8, loss=loss).fit(texts, labels)
        p = m.proba(texts)
        print(f"PASS tiny BERT trains with loss={loss}: proba shape {p.shape}, range [{p.min():.2f}, {p.max():.2f}]")
    if not all(checks.values()):
        raise SystemExit("some checks failed")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print("usage: python model.py --selftest")
