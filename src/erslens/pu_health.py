"""Power-unit health monitor: straight-line signals per lap, an online change-point detector, an
isolation-forest baseline and the checks registered on 2026-12-12 (docs/research_log.md).

Everything here works on tables already in memory; scripts/pu_health_pilot.py fetches the races.
"""
import math
import re

import numpy as np
import pandas as pd

from .overtake import straights
from .throttle import full_throttle_mask

MIN_STRAIGHT_M = 400.0
BAND_TOP_KMH = 280.0
MAX_KMH = 290.0
MIN_BAND_M = 200.0
MAX_GAP_M = 60.0
REF_LAPS = 5
HAZARD = 1 / 50
RECENT = 2
ALARM_P = 0.5
PRIOR = (0.0, 0.1, 1.0, 0.01)
MIN_EARLIER = 3
FOREST_TREES = 100
FOREST_SAMPLE = 256
FOREST_MIN_FIT = 10
CONTAMINATION = 0.02


def bands(ref: pd.DataFrame, ds: float = 5.0) -> pd.DataFrame:
    """Distance bands on the reference lap: each straight of MIN_STRAIGHT_M or more that does not cross
    the control line, from its start to where the reference speed first reaches BAND_TOP_KMH (or its
    end), kept if at least MIN_BAND_M long."""
    d = ref["distance_m"].to_numpy(dtype=float)
    v = ref["speed_kmh"].to_numpy(dtype=float)
    st = straights(d, v, ref["throttle"].to_numpy(dtype=float), float(d[-1]), [], min_m=MIN_STRAIGHT_M, ds=ds)
    rows = []
    for r in st.itertuples():
        if r.end_m <= r.start_m:
            continue
        s = np.arange(r.start_m, r.end_m, ds)
        fast = np.flatnonzero(np.interp(s, d, v) >= BAND_TOP_KMH)
        end = s[fast[0]] if len(fast) else r.end_m
        if end - r.start_m >= MIN_BAND_M:
            rows.append({"start_m": float(r.start_m), "end_m": float(end)})
    return pd.DataFrame(rows, columns=["start_m", "end_m"])


def lap_bands(lap: pd.DataFrame, band_table: pd.DataFrame, lap_length_m: float) -> pd.DataFrame:
    """Time over each band on one lap, NaN where the car was not flat out through the band, reached
    MAX_KMH in it, or the data has a gap; and the in-gear rpm/speed ratio over the valid bands."""
    d = lap["distance_m"].to_numpy(dtype=float)
    d = d * lap_length_m / d[-1]
    t = lap["time_s"].to_numpy(dtype=float)
    v = lap["speed_kmh"].to_numpy(dtype=float)
    flat = full_throttle_mask(lap["throttle"].to_numpy(dtype=float), lap["brake"].to_numpy(dtype=bool))
    times, used = [], np.zeros(len(d), bool)
    for b in band_table.itertuples():
        inside = (d >= b.start_m) & (d <= b.end_m)
        ok = (inside.sum() >= 3 and d[0] <= b.start_m and d[-1] >= b.end_m and flat[inside].all()
              and v[inside].max() < MAX_KMH)
        if ok:
            span = np.flatnonzero(inside)
            ok = np.diff(d[span[0] - (span[0] > 0): span[-1] + 2]).max() <= MAX_GAP_M
        times.append(float(np.interp(b.end_m, d, t) - np.interp(b.start_m, d, t)) if ok else np.nan)
        if ok:
            used |= inside
    gear, ratio = _gear_ratio(lap, used)
    return pd.DataFrame({"band": range(len(times)), "time_s": times}).assign(gear=gear, ratio=ratio)


def _gear_ratio(lap: pd.DataFrame, used: np.ndarray) -> tuple[float, float]:
    g = lap["gear"].to_numpy(dtype=float)[used]
    v = lap["speed_kmh"].to_numpy(dtype=float)[used]
    rpm = lap["rpm"].to_numpy(dtype=float)[used]
    gears, counts = np.unique(g[v > 0], return_counts=True)
    gears = gears[counts >= 3]
    if not len(gears):
        return np.nan, np.nan
    top = gears.max()
    pick = (g == top) & (v > 0)
    return float(top), float(np.median(rpm[pick] / v[pick]))


def own_reference(values: pd.Series, usable: pd.Series, n: int = REF_LAPS) -> pd.Series:
    """Each lap's value minus the median of the n previous usable laps that have a value; NaN until
    there are n of them."""
    out, past = [], []
    for x, ok in zip(values, usable):
        out.append(x - np.median(past[-n:]) if len(past) >= n and not np.isnan(x) else np.nan)
        if ok and not np.isnan(x):
            past.append(x)
    return pd.Series(out, index=values.index)


def car_signals(per_band: pd.DataFrame, usable: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """s1 per lap and band, and s3 per lap, from one car's lap_bands rows (columns lap, band, time_s,
    gear, ratio). usable, indexed by lap, marks the laps that may serve as reference (green, not bad
    data)."""
    times = per_band.pivot(index="lap", columns="band", values="time_s").sort_index()
    ok = usable.reindex(times.index, fill_value=False).astype(bool)
    s1 = times.apply(lambda col: own_reference(col, ok))
    per_lap = per_band.drop_duplicates("lap").set_index("lap").reindex(times.index)
    s3 = pd.Series(np.nan, index=times.index)
    for _, rows in per_lap.groupby("gear"):
        s3.loc[rows.index] = own_reference(rows["ratio"], ok.reindex(rows.index)) / rows["ratio"]
    return s1, s3


def pair_signals(s1: pd.DataFrame, s3: pd.Series, mate_s1: pd.DataFrame) -> pd.DataFrame:
    """s1 and s2 per lap, summed over the bands valid for both teammates on that lap, with s3."""
    other = mate_s1.reindex(index=s1.index, columns=s1.columns)
    both = s1.notna() & other.notna()
    out = pd.DataFrame({"s1": s1.where(both).sum(axis=1, min_count=1),
                        "s2": (s1 - other).where(both).sum(axis=1, min_count=1),
                        "n_bands": both.sum(axis=1), "s3": s3.reindex(s1.index)})
    return out[out["n_bands"] > 0]


_lgamma = np.vectorize(math.lgamma, otypes=[float])


def logsumexp(a: np.ndarray) -> float:
    top = np.max(a)
    return float(top + np.log(np.exp(a - top).sum()))


def _student_logpdf(x, mu, kappa, alpha, beta):
    df = 2 * alpha
    scale2 = beta * (kappa + 1) / (alpha * kappa)
    return (_lgamma((df + 1) / 2) - _lgamma(df / 2) - 0.5 * np.log(df * np.pi * scale2)
            - (df + 1) / 2 * np.log1p((x - mu) ** 2 / (df * scale2)))


def _update(mu, kappa, alpha, beta, x):
    return ((kappa * mu + x) / (kappa + 1), kappa + 1, alpha + 0.5,
            beta + kappa * (x - mu) ** 2 / (2 * (kappa + 1)))


def bocpd(x: np.ndarray, hazard: float = HAZARD, prior: tuple = PRIOR, recent: int = RECENT) -> np.ndarray:
    """Adams and MacKay (2007) online change-point detection with a Normal-Gamma prior and Student-t
    predictive. The state is the length of the current segment, counting the newest observation; a
    change at step t means x[t] opens a new segment and is scored under the prior. Returns, for each
    step, the posterior probability that the current segment is at most `recent` observations long."""
    x = np.asarray(x, dtype=float)
    out = np.empty(len(x))
    p0 = tuple(np.array([v]) for v in prior)
    logj, stats = None, None
    for i, xi in enumerate(x):
        new = _student_logpdf(xi, *p0)
        if logj is None:
            logj = new
            stats = _update(*p0, xi)
        else:
            grow = logj + np.log1p(-hazard) + _student_logpdf(xi, *stats)
            change = logsumexp(logj) + np.log(hazard) + new
            logj = np.concatenate([change, grow])
            stats = tuple(np.concatenate([a, b]) for a, b in zip(_update(*p0, xi), _update(*stats, xi)))
        logj = logj - logsumexp(logj)
        out[i] = np.exp(logj[:recent]).sum()
    return out


def alarms(x: np.ndarray, **kw) -> np.ndarray:
    """Alarm on a step when the recent-change probability is above ALARM_P on it and the step before,
    and the mean of those two steps is above the median of all earlier steps (the car got slower
    against its teammate); at least MIN_EARLIER earlier steps are needed."""
    x = np.asarray(x, dtype=float)
    p = bocpd(x, **kw) > ALARM_P
    out = np.zeros(len(x), bool)
    for i in range(1 + MIN_EARLIER, len(x)):
        out[i] = p[i] and p[i - 1] and x[i - 1:i + 1].mean() > np.median(x[:i - 1])
    return out


def episodes(flags: np.ndarray) -> list[tuple[int, int]]:
    """First and last index of each run of consecutive alarms."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flags.astype(int), [0]])))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def _c(n: float) -> float:
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2 * (np.log(n - 1) + np.euler_gamma) - 2 * (n - 1) / n


class IsolationForest:
    """Liu, Ting and Zhou (2008), in numpy so the project needs no new dependency."""

    def __init__(self, n_trees: int = FOREST_TREES, sample: int = FOREST_SAMPLE, seed=0):
        self.n_trees, self.sample, self.rng = n_trees, sample, np.random.default_rng(seed)

    def fit(self, X: np.ndarray) -> "IsolationForest":
        X = np.asarray(X, dtype=float)
        self.psi = min(self.sample, len(X))
        limit = int(np.ceil(np.log2(max(self.psi, 2))))
        self.trees = [self._grow(X[self.rng.choice(len(X), self.psi, replace=False)], 0, limit)
                      for _ in range(self.n_trees)]
        return self

    def _grow(self, X, depth, limit):
        if depth >= limit or len(X) <= 1:
            return len(X)
        spread = X.max(axis=0) - X.min(axis=0)
        f = int(self.rng.integers(X.shape[1]))
        if spread[f] <= 0:
            return len(X)
        cut = self.rng.uniform(X[:, f].min(), X[:, f].max())
        left = X[:, f] < cut
        return (f, cut, self._grow(X[left], depth + 1, limit), self._grow(X[~left], depth + 1, limit))

    def _path(self, x, node, depth=0):
        while isinstance(node, tuple):
            f, cut, lo, hi = node
            node, depth = (lo if x[f] < cut else hi), depth + 1
        return depth + _c(node)

    def score(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        h = np.array([[self._path(x, t) for t in self.trees] for x in X]).mean(axis=1)
        return 2.0 ** (-h / _c(self.psi))


def forest_flags(X: np.ndarray, seed: int = 0, min_fit: int = FOREST_MIN_FIT,
                 contamination: float = CONTAMINATION) -> np.ndarray:
    """Flag each row whose score beats the (1 - contamination) quantile of a forest fitted on the
    earlier rows; rows with a missing value are neither scored nor used."""
    X = np.asarray(X, dtype=float)
    good = ~np.isnan(X).any(axis=1)
    out = np.zeros(len(X), bool)
    for i in range(len(X)):
        past = X[:i][good[:i]]
        if not good[i] or len(past) < min_fit:
            continue
        forest = IsolationForest(seed=[seed, i]).fit(past)
        out[i] = forest.score(X[i])[0] > np.quantile(forest.score(past), 1 - contamination)
    return out


SC = re.compile(r"(?<!VIRTUAL )SAFETY CAR DEPLOYED")
VSC = re.compile(r"\bVSC DEPLOYED|VIRTUAL SAFETY CAR DEPLOYED")
ENDS = re.compile(r"IN THIS LAP|ENDING|TRACK CLEAR")


def neutral_periods(messages: list[dict], session_end: pd.Timestamp) -> list[dict]:
    """Safety Car, Virtual Safety Car and red-flag periods from race-control messages. Each runs from
    its message to the first later message that announces its end (IN THIS LAP, ENDING, TRACK CLEAR,
    or a green or clear track flag), or to the end of the session."""
    msgs = sorted(messages, key=lambda m: m["date"])
    out = []
    for i, m in enumerate(msgs):
        text = (m.get("message") or "").upper()
        kind = ("VSC" if VSC.search(text) else "SC" if SC.search(text)
                else "RED" if (m.get("flag") or "").upper() == "RED" else None)
        if kind is None:
            continue
        end = session_end
        for n in msgs[i + 1:]:
            t, flag = (n.get("message") or "").upper(), (n.get("flag") or "").upper()
            if ENDS.search(t) or (flag in ("GREEN", "CLEAR") and (n.get("scope") or "Track") == "Track"):
                end = pd.Timestamp(n["date"])
                break
        out.append({"kind": kind, "start": pd.Timestamp(m["date"]), "end": end})
    return out


def overlaps(start: pd.Timestamp, end: pd.Timestamp, periods: list[dict], kinds=("SC", "VSC", "RED")) -> bool:
    return any(p["kind"] in kinds and start <= p["end"] and end >= p["start"] for p in periods)


def v1(rows: pd.DataFrame, last: int = 5, factor: float = 2.0) -> dict:
    """rows: one per green lap, or per green lap and straight, with columns car, lap, rejected. Passes if
    the cleaning rejects each car's last `last` laps at no more than `factor` times the rate of its other
    laps, pooled over rows."""
    final = rows.groupby("car")["lap"].transform(lambda s: s >= np.unique(s.to_numpy())[-min(last, s.nunique())])
    late, other = rows.loc[final, "rejected"], rows.loc[~final, "rejected"]
    r_late = float(late.mean()) if len(late) else 0.0
    r_other = float(other.mean()) if len(other) else 0.0
    return {"late_laps": int(len(late)), "late_rate": r_late, "other_laps": int(len(other)),
            "other_rate": r_other, "pass": bool(r_late <= factor * r_other)}


def ph1(alarm_laps: dict, problem_laps: dict, window: int = 3, needed: int = 2) -> dict:
    """alarm_laps: incident id -> laps on which that car alarmed; problem_laps: incident id -> lap, or
    None where the car has no data (counted as not flagged)."""
    hits = {k: p is not None and any(p - window < a <= p for a in alarm_laps.get(k, []))
            for k, p in problem_laps.items()}
    return {"hits": hits, "pass": sum(hits.values()) >= needed}


def ph2(episodes_per_race: dict, limit: int = 1) -> dict:
    """episodes_per_race: race -> number of alarm episodes on cars with no reported problem."""
    return {"per_race": episodes_per_race, "pass": all(n <= limit for n in episodes_per_race.values())}


def ph3(laps: pd.DataFrame, factor: float = 1.5, flag: str = "both_clip") -> dict:
    """laps: one row per detector lap with a clipping flag, with columns `flag` (in the pilot, both
    teammates clip) and alarm."""
    clip, other = laps[laps[flag]], laps[~laps[flag]]
    r_clip = float(clip["alarm"].mean()) if len(clip) else 0.0
    r_other = float(other["alarm"].mean()) if len(other) else 0.0
    return {"clip_laps": int(len(clip)), "clip_rate": r_clip, "other_laps": int(len(other)),
            "other_rate": r_other, "pass": bool(r_clip <= factor * r_other)}
