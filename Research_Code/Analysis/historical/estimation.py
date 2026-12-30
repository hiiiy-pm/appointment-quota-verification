"""Historical fold-specific encoding, cutoff metrics and paired resampling."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


def crossfit(data, y, cols, splits):
    val = np.zeros(len(data))
    for tr, te in splits:
        train, test = data.loc[tr, cols].copy(), data.loc[te, cols].copy()
        keep = []
        m = []
        for c in cols:
            nominal = not pd.api.types.is_numeric_dtype(train[c])
            if nominal:
                cats = sorted(train[c].dropna().astype(str).unique())
                lookup = {v: i for i, v in enumerate(cats)}
                train[c] = train[c].map(lookup)
                test[c] = test[c].map(lookup)
            if train[c].nunique() > 1:
                keep.append(c)
                m.append(nominal and len(cats) <= 250)
        model = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.08,
            early_stopping=False,
            categorical_features=np.array(m) if any(m) else None,
            random_state=2026,
        )
        model.fit(train[keep].to_numpy(float), y[tr])
        val[te] = model.predict_proba(test[keep].to_numpy(float))[:, 1]
    return val


def point(y, p, pt):
    k = (len(p) + 9) // 10
    ix = np.argsort(-p, kind="stable")
    flagged = np.zeros(len(p), bool)
    flagged[ix[:k]] = True
    info = dict(
        seats=k, hits=int(y[flagged].sum()), tied_at_cut=bool(p[ix[k - 1]] == p[ix[k]])
    )
    for name, g in [("PT", pt), ("FT", ~pt)]:
        info[name] = dict(
            events=int(y[g].sum()),
            hit=int(y[g & flagged].sum()),
            false_alarms=int((1 - y[g & flagged]).sum()),
            FNR=float(1 - flagged[g & (y == 1)].mean()),
            FPR=float(flagged[g & (y == 0)].mean()),
        )
    return info


def stats(y, p, weights):
    ix = np.argsort(-p, kind="stable")
    target = y[ix]
    groups = np.cumsum(np.r_[True, np.diff(p[ix]) != 0]) - 1
    auc = np.zeros(len(weights))
    recall = np.zeros(len(weights))
    k = (len(p) + 9) // 10
    for i, w in enumerate(weights):
        w = w[ix]
        pos = np.bincount(groups, w * target)
        neg = np.bincount(groups, w * (1 - target))
        auc[i] = np.sum(neg * (np.cumsum(pos) - 0.5 * pos)) / (pos.sum() * neg.sum())
        if i == 0:
            recall[i] = target[:k].sum() / pos.sum()
        else:
            cut = np.cumsum(w)
            j = np.searchsorted(cut, k)
            recall[i] = (
                (w[:j] * target[:j]).sum()
                + (k - (cut[j - 1] if j > 0 else 0)) * target[j]
            ) / pos.sum()
    return auc, recall


def est(x):
    return [float(x[0]), *np.percentile(x[1:], [2.5, 97.5]).tolist()]
