"""Real twins: two trips of one car over the same road at nearly the same speed, and what its battery did on each.

Everything used to choose a pair is visible from outside (position, speed, air temperature). The battery is
only read afterwards, so the difference left between twins is what no speed-only method can explain.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

STEP_M = 10.0
ENGINE_ON_RPM = 400
M_PER_DEG = 111_320.0
MAX_GAP_S = 10.0


def trip_table(g: pd.DataFrame) -> pd.DataFrame | None:
    """A gap-free recording every STEP_M metres: position, speed, time, running totals of battery energy and engine time."""
    t = g["Timestamp(ms)"].to_numpy() / 1e3
    if len(t) < 20:
        return None
    v = g["Vehicle Speed[km/h]"].to_numpy() / 3.6
    dt = np.diff(t, append=t[-1])
    before = lambda x: np.concatenate([[0.0], np.cumsum(x * dt)[:-1]])  # noqa: E731
    s = before(v)
    if s[-1] < 100:
        return None
    lat, lon = g["Latitude[deg]"].to_numpy(), g["Longitude[deg]"].to_numpy()
    fix = np.concatenate([[True], (np.diff(lat) != 0) | (np.diff(lon) != 0)])
    grid = np.arange(0.0, s[-1], STEP_M)
    s_up = s + np.arange(len(s)) * 1e-9
    at = lambda y: np.interp(grid, s_up, y)  # noqa: E731
    pos = lambda y: np.interp(grid, s_up[fix], y[fix])  # noqa: E731
    rpm = g["Engine RPM[RPM]"].fillna(0).to_numpy()
    out = {"s": grid, "t": at(t), "v": at(v), "lat": pos(lat), "lon": pos(lon), "engine_s": at(before(rpm > ENGINE_ON_RPM)),
           "oat": at(g["OAT[DegC]"].to_numpy())}
    if "HV Battery Current[A]" in g:
        out["kwh"] = at(before(-g["HV Battery Current[A]"].to_numpy() * g["HV Battery Voltage[V]"].to_numpy())) / 3.6e6
    return pd.DataFrame(out)


def car_tables(d: pd.DataFrame) -> list[pd.DataFrame]:
    out = []
    for (day, trip), g in d.groupby(["DayNum", "Trip"], sort=True):
        g = g.sort_values("Timestamp(ms)").drop_duplicates("Timestamp(ms)")
        for _, part in g.groupby((g["Timestamp(ms)"].diff() > MAX_GAP_S * 1e3).cumsum()):
            x = trip_table(part)
            if x is not None:
                out.append(x.assign(day=day, trip=trip))
    return out


def find_twins(tables: list[pd.DataFrame], length_m: float, near_m: float = 30.0, max_speed_rms: float = 5.0,
               max_oat: float = 5.0) -> pd.DataFrame:
    """For every stretch of length_m, its closest twin in speed among the car's other trips; each pair counted once."""
    n = int(length_m / STEP_M)
    kept = [k for k, x in enumerate(tables) if len(x) > n]
    tables = [tables[k] for k in kept]
    if len(tables) < 2:
        return pd.DataFrame()
    lat0 = np.mean([x.lat.mean() for x in tables])
    xy = [np.c_[x.lon * M_PER_DEG * np.cos(np.radians(lat0)), x.lat * M_PER_DEG] for x in tables]
    owner = np.concatenate([np.full(len(p), k) for k, p in enumerate(xy)])
    index = np.concatenate([np.arange(len(p)) for p in xy])
    tree = cKDTree(np.concatenate(xy))
    trips = np.array([x.trip.iloc[0] for x in tables])
    check = np.linspace(0, n, 11).astype(int)
    rows, seen = [], set()
    v = [x.v.to_numpy() * 3.6 for x in tables]
    oat = [x.oat.to_numpy() for x in tables]
    for a in range(len(tables)):
        for i in range(0, len(xy[a]) - n, n):
            hits = np.array(tree.query_ball_point(xy[a][i], near_m), dtype=int)
            hits = hits[(trips[owner[hits]] != trips[a]) & (index[hits] + n < np.array([len(xy[k]) for k in owner[hits]]))] if len(hits) else hits
            best = None
            for b in np.unique(owner[hits]):
                j_all = index[hits[owner[hits] == b]]
                j = j_all[np.argmin(np.linalg.norm(xy[b][j_all] - xy[a][i], axis=1))]
                if np.linalg.norm(xy[b][j + check] - xy[a][i + check], axis=1).max() > near_m or abs(oat[a][i] - oat[b][j]) > max_oat:
                    continue
                rms = float(np.sqrt(np.mean((v[a][i:i + n + 1] - v[b][j:j + n + 1]) ** 2)))
                if rms <= max_speed_rms and (best is None or rms < best[0]):
                    best = (rms, b, j)
            if best is None:
                continue
            rms, b, j = best
            key = tuple(sorted([(a, i // n), (b, j // n)]))
            if key in seen:
                continue
            seen.add(key)
            row = {"rec_a": kept[a], "i_a": i, "rec_b": kept[b], "i_b": int(j), "speed_rms_kmh": rms,
                   "mean_kmh": v[a][i:i + n + 1].mean()}
            rows.append(row)
    return pd.DataFrame(rows)


def read_battery(pairs: pd.DataFrame, tables: list[pd.DataFrame], length_m: float) -> pd.DataFrame:
    """Battery energy (Wh/km) and the share of time the engine ran, on both sides of every pair."""
    n = int(length_m / STEP_M)
    out = pairs.copy()
    for side in "ab":
        rec, i = pairs[f"rec_{side}"].to_numpy(), pairs[f"i_{side}"].to_numpy()
        gain = lambda c: np.array([tables[r][c].iat[k + n] - tables[r][c].iat[k] for r, k in zip(rec, i)])  # noqa: B023,E731
        out[f"wh_km_{side}"] = gain("kwh") * 1e6 / length_m
        out[f"engine_{side}"] = gain("engine_s") / gain("t")
    return out


def explained(p: pd.DataFrame) -> float:
    """Share of the battery's variation that twins share: the most any method could explain from speed, road and
    weather at this closeness of match. For two draws from the same conditions, half the mean squared difference is
    the variance those conditions leave open. It is negative when twins differ more than random stretches do."""
    both = np.concatenate([p.wh_km_a, p.wh_km_b])
    return float(1 - np.mean((p.wh_km_a - p.wh_km_b) ** 2) / 2 / both.var())


def groups(p: pd.DataFrame) -> dict[str, pd.Series]:
    lo, hi = np.minimum(p.engine_a, p.engine_b), np.maximum(p.engine_a, p.engine_b)
    return {"battery_only": hi == 0, "engine_used": hi > 0, "same_engine_share": (hi > 0) & (hi - lo <= 0.1),
            "engine_throughout": lo > 0.9}
