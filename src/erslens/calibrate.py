"""Calibrated race forecasts from the model's drop: a probability of clipping and a corrected size with
an 80% range (research log, 2026-12-02). Fitted on the hindcast races; numpy only, so the race-week job
needs nothing new."""
import numpy as np
import pandas as pd

ALPHA = 0.2


def fit_logistic(x, y, c: float = 1.0, iters: int = 100) -> np.ndarray:
    """Intercept and slope of an L2-penalised logistic regression, the objective of scikit-learn's
    LogisticRegression(C=c): penalty 0.5 * slope**2 / c, intercept unpenalised. Newton's method."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    X = np.column_stack([np.ones_like(x), x])
    pen = np.diag([0.0, 1.0 / c])
    beta = np.zeros(2)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-X @ beta))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + pen, X.T @ (p - y) + pen @ beta)
        beta -= step
        if np.abs(step).max() < 1e-12:
            break
    return beta


def prob(beta: np.ndarray, x) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(beta[0] + beta[1] * np.asarray(x, float))))


def fit_line(x, y) -> tuple[float, float]:
    b, a = np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)
    return float(a), float(b)


def jackknife_plus(x, y, x_new: float, alpha: float = ALPHA, unbounded: bool = False) -> tuple[float, float]:
    """Jackknife+ interval (Barber, Candes, Ramdas and Tibshirani 2021) for the line fit. With unbounded,
    a level the races cannot support gives an infinite end instead of an error (adaptive levels)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    lo, hi = np.empty(n), np.empty(n)
    for j in range(n):
        keep = np.arange(n) != j
        a, b = fit_line(x[keep], y[keep])
        r = abs(y[j] - (a + b * x[j]))
        lo[j], hi[j] = a + b * x_new - r, a + b * x_new + r
    k_lo, k_hi = int(np.floor(alpha * (n + 1))), int(np.ceil((1 - alpha) * (n + 1)))
    if (k_lo < 1 or k_hi > n) and not unbounded:
        raise ValueError(f"{n} races are too few for a {1 - alpha:.0%} jackknife+ interval")
    return (float(np.sort(lo)[min(k_lo, n) - 1]) if k_lo >= 1 else -np.inf,
            float(np.sort(hi)[max(k_hi, 1) - 1]) if k_hi <= n else np.inf)


def adaptive_alpha(misses, alpha: float = ALPHA, step: float = 0.05) -> float:
    """Level for the next race after past misses (1 outside, 0 inside), adaptive conformal inference
    (Gibbs and Candes 2021)."""
    a = alpha
    for m in misses:
        a += step * (alpha - m)
    return a


def forecast(model_drop, observed_drop, clipped, new_drop: float) -> dict:
    """Probability of clipping, corrected drop and its 80% range for a race whose model drop is new_drop.
    A real drop cannot be negative, so the range starts at 0 at the lowest."""
    beta = fit_logistic(model_drop, clipped)
    a, b = fit_line(model_drop, observed_drop)
    return {"p_clip": round(float(prob(beta, new_drop)), 3), "size_kmh": round(a + b * new_drop, 1),
            "size_80_kmh": size_range(model_drop, observed_drop, new_drop)}


def size_range(model_drop, observed_drop, new_drop: float, alpha: float = ALPHA) -> list:
    """[low, high] in km/h, low floored at 0; high None when unbounded."""
    lo, hi = jackknife_plus(model_drop, observed_drop, new_drop, alpha, unbounded=alpha != ALPHA)
    return [round(max(lo, 0.0), 1), None if np.isinf(hi) else round(hi, 1)]


def inside(rng: list, value: float) -> bool:
    return rng[0] <= value and (rng[1] is None or value <= rng[1])


def leave_one_out(table: pd.DataFrame) -> pd.DataFrame:
    """Each race forecast from a fit on the others. table: model_drop_kmh, observed_drop_kmh, clip_share."""
    x = table.model_drop_kmh.to_numpy(float)
    y = table.observed_drop_kmh.to_numpy(float)
    c = (table.clip_share.to_numpy(float) >= 0.5).astype(float)
    rows = []
    for i in range(len(table)):
        k = np.arange(len(table)) != i
        a, b = fit_line(x[k], y[k])
        lo, hi = jackknife_plus(x[k], y[k], x[i])
        rows.append({"p_clip": float(prob(fit_logistic(x[k], c[k]), x[i])), "base_rate": float(c[k].mean()),
                     "size_kmh": a + b * x[i], "lo80": lo, "hi80": hi})
    out = pd.concat([table.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out["clipped"] = c.astype(int)
    out["covered"] = (out.observed_drop_kmh >= out.lo80) & (out.observed_drop_kmh <= out.hi80)
    return out


def scores(loo: pd.DataFrame, clip_kmh: float = 3.0) -> dict:
    rule = (loo.model_drop_kmh >= clip_kmh).astype(float)
    return {"brier": float(((loo.p_clip - loo.clipped) ** 2).mean()),
            "brier_base_rate": float(((loo.base_rate - loo.clipped) ** 2).mean()),
            "brier_hard_rule": float(((rule - loo.clipped) ** 2).mean()),
            "mae_kmh": float((loo.size_kmh - loo.observed_drop_kmh).abs().mean()),
            "mae_raw_kmh": float((loo.model_drop_kmh - loo.observed_drop_kmh).abs().mean()),
            "covered": int(loo.covered.sum()), "n": len(loo),
            "mean_width_kmh": float((loo.hi80 - loo.lo80).mean())}
