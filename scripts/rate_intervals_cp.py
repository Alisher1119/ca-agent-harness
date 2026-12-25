"""Exact (Clopper-Pearson) 95% interval; non-integer k (a mean over detector seeds) is allowed in the beta form."""
from scipy.stats import beta


def cp(k, n):
    return (0.0 if k <= 0 else float(beta.ppf(0.025, k, n - k + 1)), 1.0 if k >= n else float(beta.ppf(0.975, k + 1, n - k)))
