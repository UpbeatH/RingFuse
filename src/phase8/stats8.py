"""Paired-round hierarchical bootstrap (seed=17, 10,000 resamples across 3 builds then rounds) and break-even K* calculator."""
from collections import Counter, defaultdict
from statistics import median, mean
import math


def med(v):
    return median(v) if v else None


def desc(v):
    if not v:
        return None
    v = sorted(v)
    n = len(v)

    def quantile(q):
        i = (n - 1) * q
        lo = int(i)
        return v[lo] + (v[min(lo + 1, n - 1)] - v[lo]) * (i - lo)

    return dict(n=n, median=median(v), mean=mean(v), min=v[0], max=v[-1], p25=quantile(0.25), p75=quantile(0.75))


def draw(n):
    import numpy as np
    gen = np.random.default_rng(17)
    bs = gen.integers(0, 3, (10000, 3, 1))
    rounds = gen.integers(0, n, (10000, 3, n))
    return (bs * n + rounds).reshape(10000, n * 3)


def interval(v, ix):
    import numpy as np
    values = np.asarray(v, dtype=np.float64)[ix]
    return np.percentile(np.median(values, axis=1), [2.5, 97.5]).tolist()
