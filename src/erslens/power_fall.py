"""The FIA's limit on how fast electrical power may fall at full throttle, in the lap-time optimum.

Section C Issue 21 (19 October 2026), C5.12.6-C5.12.7: while the ERS-K gives more than 100 kW of electrical
(DC) power, that power may fall by at most 50 or 100 kW in any 1 s, by circuit. It may fall faster below
210 km/h, off full throttle, or where the speed taper of C5.2.8 itself requires it.

The most lenient reading is used: power is free at the start of every full-throttle run, although C5.12.4 allows
a cut of only 150 kW there, and power may rise again, although C5.12.5 allows that only with Boost. So the
effect found is the least the rule can have.

The solver gains one state, the electrical power at the previous point; FREE_W stands for any level from which the
next power is unrestricted. A step's outcome does not depend on that state, only whether it is legal, so each (speed,
charge) state steps every command once and then takes the best legal one per level. The kernel is one source for a GPU
(ERSLENS_DP_BACKEND=cuda) and, compiled as C++, for a CPU.
"""
import ctypes
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .cuda_dp import KERNEL, constants
from .jaxsim import _mguk_cap, _step, params_of, simulate_laps, static_track
from .params import CarParams
from .physics import braking_envelope, mguk_cap_kmh
from .track import Track

FREE_W = 100e3
LEVEL_STEP_W = 12.5e3
# Seconds per joule short at the line. optimal.py's 1e-3 is so steep that, blurred by the charge grid, it makes the
# lap finish with 0.1-0.4 MJ to spare (research log, 2026-12-23); this is still several times what a joule is worth.
FINISH_S_PER_J = 1e-6
MAX_LEVELS = 64
EXEMPT_BELOW_KMH = 210.0
ENVELOPE_TOL = 1e-6
SLACK_W = 1.0      # rounding only: it applies per 5 m, so 1 kW here would add about 16 kW to every second
# Per watt of illegal fall: 1 s for 100 kW, far above the few hundredths of a second it could gain.
PENALTY_S_PER_W = 1e-5


def levels(car: CarParams) -> np.ndarray:
    top = car.mguk_power_w / car.eta_deploy
    return np.arange(FREE_W, top + LEVEL_STEP_W, LEVEL_STEP_W)


def _kernel() -> str:
    """cuda_dp's step with the previous power as a third state, derived from its source so the physics stay one text."""
    head, loop = KERNEL.split("    double best = 1e300;")
    loop = loop[loop.index("    for (int u = 0"):]
    head = head.replace("dp_step(", "dp_step_legal(").replace(
        "const double* __restrict__ k, double deploy_cap)",
        "const double* __restrict__ k, double deploy_cap, int nl, double w0, double dw, double rate, double free_w,\n"
        "    double exempt_ms, double tol, double slack, double penalty)")
    setup = """
    double floor_w[MAX_LEVELS], best[MAX_LEVELS];
    const double taper_w = cap_k / ed;
    for (int l = 0; l < nl; ++l) {
        best[l] = 1e300;
        const double f = fmin(w0 + l * dw - rate * ds / fmax(v, 1.0), taper_w);
        floor_w[l] = (f >= free_w && v >= exempt_ms) ? f : -1e30;  // below any harvest power
    }
"""
    loop = loop.replace("for (int u = 0; u < nu; ++u) {", "for (int u = 0; u < nu + nl; ++u) {\n"
                        "        if (u >= nu && floor_w[u - nu] < 0.0) continue;\n"
                        "        const double raw = u < nu ? cmd[u] : floor_w[u - nu] * ed;")
    loop = loop.replace("const bool coast = cmd[u] <=", "const bool coast = raw <=")
    loop = loop.replace("const double c = coast ? cmd[u] - ", "const double c = coast ? raw - ").replace(": cmd[u];", ": raw;")
    old = loop[loop.index("        const double interp ="):]
    new = """        const bool flat_out = v_next < target - tol;
        const double power = deploy * inv_ed - (ice_h + brake_h + lift_h) * eh;
        const double cw = ((flat_out ? fmax(power, free_w) : free_w) - w0) / dw;
        const double fw = floor(cw), ww1 = cw - fw, ww0 = 1.0 - ww1;
        const int w_lo = min(max((int)fw, 0), nl - 1), w_hi = min(max((int)fw + 1, 0), nl - 1);
        const double* q00 = value_next + ((size_t)v_lo * ns + s_lo) * nl;
        const double* q01 = value_next + ((size_t)v_lo * ns + s_hi) * nl;
        const double* q10 = value_next + ((size_t)v_hi * ns + s_lo) * nl;
        const double* q11 = value_next + ((size_t)v_hi * ns + s_hi) * nl;
        const double cost = dt + price * e_in
            + ww0 * (wv0 * (ws0 * q00[w_lo] + ws1 * q01[w_lo]) + wv1 * (ws0 * q10[w_lo] + ws1 * q11[w_lo]))
            + ww1 * (wv0 * (ws0 * q00[w_hi] + ws1 * q01[w_hi]) + wv1 * (ws0 * q10[w_hi] + ws1 * q11[w_hi]));
        for (int l = 0; l < nl; ++l) {
            const double over = floor_w[l] - power - slack;
            const double total = cost + penalty * ((flat_out && over > 0.0) ? over : 0.0);
            best[l] = total < best[l] ? total : best[l];
        }
    }
    for (int l = 0; l < nl; ++l) value_out[((size_t)iv * ns + is) * nl + l] = best[l];
}
"""
    return (head + setup + loop.replace(old, new)).replace("MAX_LEVELS", str(MAX_LEVELS))


KERNEL_LEGAL = _kernel()
CPU_STUB = """#include <cmath>
#include <cstddef>
#include <algorithm>
using std::fmin; using std::fmax; using std::sqrt; using std::floor; using std::min; using std::max;
#define __global__
#define __restrict__
struct D { int x, y; };
static thread_local D blockIdx, blockDim, threadIdx;
"""
CPU_LOOP = """
extern "C" void rows(int first, int last, const double* vn, double* out, const double* cmd, const double* vg, const double* sg,
    int nv, int ns, int nu, double v0, double dv, double dsoc, double target, int straight, double price, const double* k,
    double cap, int nl, double w0, double dw, double rate, double free_w, double exempt, double tol, double slack, double pen) {
  blockDim.x = 1; threadIdx.x = 0;
  for (int iv = first; iv < last; ++iv) for (int is = 0; is < ns; ++is) {
    blockIdx.y = iv; blockIdx.x = is;
    dp_step_legal(vn, out, cmd, vg, sg, nv, ns, nu, v0, dv, dsoc, target, straight, price, k, cap,
                  nl, w0, dw, rate, free_w, exempt, tol, slack, pen);
  }
}
"""


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    compiler = next((c for c in ("c++", "g++", "clang++") if shutil.which(c)), None)
    if compiler is None:
        raise RuntimeError("the power-fall limit needs a C++ compiler, or ERSLENS_DP_BACKEND=cuda on a GPU")
    folder = Path(tempfile.mkdtemp(prefix="erslens_"))
    (folder / "k.cpp").write_text(CPU_STUB + KERNEL_LEGAL + CPU_LOOP)
    build = [compiler, "-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(folder / "k.so"), str(folder / "k.cpp")]
    for tuned in (["-march=native"], ["-mcpu=native"], []):  # not every compiler for Apple silicon knows the first two
        done = subprocess.run([*build, *tuned], capture_output=True, text=True)
        if done.returncode == 0:
            break
    else:
        raise RuntimeError(f"{compiler} could not build the power-fall kernel:\n{done.stderr}")
    lib = ctypes.CDLL(str(folder / "k.so"))
    dp, d, i = ctypes.c_void_p, ctypes.c_double, ctypes.c_int
    lib.rows.argtypes = [i, i, dp, dp, dp, dp, dp, i, i, i, d, d, d, d, i, d, dp, d, i, d, d, d, d, d, d, d, d]
    lib.rows.restype = None
    return lib


def _interp3(value, grid, w, v, s, held):
    """Trilinear lookup of value[speed, charge, level] at arrays of points, clamped at the edges."""
    total = np.zeros(len(v))
    parts = []
    for x, axis in ((v, grid.v_ms), (s, grid.soc_j), (held, w)):
        c = (x - axis[0]) / (axis[1] - axis[0])
        f = np.floor(c)
        lo = np.clip(f.astype(int), 0, len(axis) - 1)
        parts.append((lo, np.clip(f.astype(int) + 1, 0, len(axis) - 1), c - f))
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                pick = [p[side] for p, side in zip(parts, (a, b, c))]
                weight = np.prod([p[2] if side else 1.0 - p[2] for p, side in zip(parts, (a, b, c))], axis=0)
                total += weight * value[pick[0], pick[1], pick[2]]
    return total


class _Table:
    """One point's values in single precision. Below 210 km/h the rule does not apply, so the previous power makes no
    difference there and one level is kept."""

    def __init__(self, value, exempt_rows: int):
        self.cut = min(exempt_rows, len(value))
        self.low, self.high = value[:self.cut, :, 0].astype(np.float32), value[self.cut:].astype(np.float32)

    def __getitem__(self, at):
        row, charge, level = at
        low = self.low[np.minimum(row, self.cut - 1), charge]
        if not len(self.high):
            return low
        return np.where(row < self.cut, low, self.high[np.clip(row - self.cut, 0, len(self.high) - 1), charge, level])


class CompiledLegal:
    """optimal._Compiled with the electrical power of the previous point as a third state."""

    def __init__(self, track: Track, car: CarParams, grid, terminal: bool):
        if car.lift_coast:
            raise ValueError("the power-fall limit is not implemented together with lift-and-coast")
        unlimited = car.with_(harvest_per_lap_j=np.inf)
        st = static_track(track, car)
        p, mass = params_of(car), car.mass_kg + car.fuel_kg
        self.grid, self.terminal, self.car = grid, terminal, car
        self.v0 = float(st.env[-1])
        self.env, self.straight, self.cap = (np.asarray(a) for a in (st.env, st.straight, st.deploy_cap))
        self.w = levels(car)
        if len(self.w) > MAX_LEVELS:
            raise ValueError(f"{len(self.w)} power levels, the kernel holds {MAX_LEVELS}")
        self.ds, self.ed = st.ds, float(p["eta_deploy"])
        self.k = constants(p, unlimited, st.ds, mass)
        # A car is never above the envelope, so faster rows are never read: two spare rows cover the lookup.
        reach = np.roll(self.env, 1) - grid.v_ms[0]
        self.exempt_rows = int((grid.v_ms < EXEMPT_BELOW_KMH / 3.6).sum())
        self.rows = np.minimum(np.floor(reach / (grid.v_ms[1] - grid.v_ms[0])).astype(int) + 3, len(grid.v_ms))

        def outcomes(v, s, last, cmd, target, straight, cap):
            """Every command's next state, cost terms and watts of illegal fall, by the simulator's own step."""
            floor = jnp.minimum(last - car.power_fall_w_per_s * st.ds / jnp.maximum(v, 1.0), _mguk_cap(v, car) / p["eta_deploy"])
            bound = (floor >= FREE_W) & (v * 3.6 >= EXEMPT_BELOW_KMH)
            cmd = jnp.concatenate([cmd, jnp.where(bound, floor * p["eta_deploy"], cmd[-1])[None]])
            (v_n, s_n, e_in), out = _step(p, unlimited, st.ds, mass, (v, s, 0.0), (cmd, target, straight, cap))
            power = out[2] / p["eta_deploy"] - out[3] * p["eta_harvest"]
            flat_out = v_n < target - ENVELOPE_TOL
            short = jnp.where(bound & flat_out, jnp.maximum(0.0, floor - power - SLACK_W), 0.0)
            return cmd, v_n, s_n, e_in, out[4], jnp.where(flat_out, jnp.maximum(power, FREE_W), FREE_W), short

        def planned_harvest(cmd, soc0):
            out = simulate_laps(p, cmd, st, unlimited, 1, soc0 / car.es_capacity_j, self.v0)
            return (out["harvest"][0] * out["dt"][0]).sum() * car.eta_harvest

        self.outcomes = jax.jit(outcomes)
        self.planned_harvest = jax.jit(planned_harvest)
        self._replay = jax.jit(lambda cmd, soc0: simulate_laps(p, cmd, st, car, 1, soc0 / car.es_capacity_j, self.v0))

    def replay(self, cmd, soc0):
        return {k: a[0] for k, a in self._replay(cmd, soc0).items()}

    def _end(self, soc0):
        shape = (len(self.grid.v_ms), len(self.grid.soc_j), len(self.w))
        miss = np.maximum(0.0, soc0 - self.grid.soc_j)[None, :, None] * FINISH_S_PER_J
        return np.ascontiguousarray(np.broadcast_to(miss if self.terminal else 0.0, shape), dtype=np.float64)

    def _scalars(self, i, price):
        g = self.grid
        return ((float(g.v_ms[0]), float(g.v_ms[1] - g.v_ms[0]), float(g.soc_j[1] - g.soc_j[0]), float(self.env[i]),
                 int(bool(self.straight[i])), float(price)),
                (float(self.cap[i]), len(self.w), float(self.w[0]), LEVEL_STEP_W, float(self.car.power_fall_w_per_s), FREE_W,
                 EXEMPT_BELOW_KMH / 3.6, ENVELOPE_TOL, SLACK_W, PENALTY_S_PER_W))

    def backward(self, soc0, price):
        """Value tables from the last point to the first; single precision is kept for the forward pass only."""
        from .optimal import dp_backend

        v_end = self._end(float(soc0))
        values = [None] * len(self.env)
        (self._gpu if dp_backend() == "cuda" else self._cpu)(values, v_end, float(price))
        return values, v_end

    def _cpu(self, values, v_end, price):
        lib, (nv, ns, _) = _library(), v_end.shape
        fixed = [np.ascontiguousarray(a, dtype=np.float64) for a in (self.grid.cmd_w, self.grid.v_ms, self.grid.soc_j)]
        workers = os.cpu_count() or 1
        nxt, out = v_end.copy(), np.empty_like(v_end)
        with ThreadPoolExecutor(workers) as pool:
            for i in range(len(self.env) - 1, -1, -1):
                a, b = self._scalars(i, price)
                cuts = np.linspace(0, self.rows[i], 4 * workers + 1).astype(int)
                row = lambda c: lib.rows(int(c[0]), int(c[1]), nxt.ctypes.data, out.ctypes.data, *(f.ctypes.data for f in fixed),
                                         nv, ns, len(fixed[0]), *a, self.k.ctypes.data, *b)
                list(pool.map(row, zip(cuts[:-1], cuts[1:])))
                values[i] = _Table(out[:self.rows[i]], self.exempt_rows)
                nxt, out = out, nxt

    def _gpu(self, values, v_end, price):
        import cupy as cp

        kernel = _gpu_kernel()
        (nv, ns, _), block = v_end.shape, 128
        fixed = [cp.asarray(a, dtype=cp.float64) for a in (self.grid.cmd_w, self.grid.v_ms, self.grid.soc_j)]
        k, nxt, out = cp.asarray(self.k), cp.asarray(v_end), cp.empty(v_end.shape)
        for i in range(len(self.env) - 1, -1, -1):
            a, b = self._scalars(i, price)
            ints = lambda t: tuple(np.int32(x) if isinstance(x, int) else x for x in t)
            kernel(((ns + block - 1) // block, int(self.rows[i])), (block,),
                   (nxt, out, *fixed, np.int32(nv), np.int32(ns), np.int32(len(self.grid.cmd_w)), *ints(a), k, *ints(b)))
            values[i] = _Table(cp.asnumpy(out[:self.rows[i]].astype(cp.float32)), self.exempt_rows)
            nxt, out = out, nxt

    def forward(self, values, v_end, soc0, price):
        v, s, last, cmds = self.v0, float(soc0), FREE_W, []
        u = jnp.asarray(self.grid.cmd_w)
        start = _interp3(values[0], self.grid, self.w, np.array([v]), np.array([s]), np.array([last]))[0]
        for i in range(len(self.env)):
            cmd, v_n, s_n, e_in, dt, held, short = (np.asarray(a) for a in self.outcomes(v, s, last, u, self.env[i], self.straight[i], self.cap[i]))
            ahead = values[i + 1] if i + 1 < len(values) else v_end
            j = int(np.argmin(dt + price * e_in + PENALTY_S_PER_W * short + _interp3(ahead, self.grid, self.w, v_n, s_n, held)))
            cmds.append(cmd[j])
            v, s, last = float(v_n[j]), float(s_n[j]), float(held[j])
        return jnp.asarray(cmds), start


def find_price(attempt, budget: float, price: float = 0.0, near: float = 0.003, tries: int = 12):
    """The fastest lap found within the recharge budget: the price rises or falls until the planned harvest is
    within `near` of the budget. attempt(price) returns (solution, planned harvest)."""
    lo = hi = best = None
    for n in range(tries):
        sol, harvest = attempt(price)
        if harvest <= budget:
            if best is None or sol.lap_time_sim_s < best.lap_time_sim_s:
                best = sol
            if price == 0.0 or harvest >= (1.0 - near) * budget:
                return best
            hi = (price, harvest)
        else:
            lo = (price, harvest)
        if hi is None:
            price = max(2.0 * price, 5e-8)
        elif lo is None:
            price = 0.5 * price if price > 1e-8 else 0.0
        else:
            share = 0.5
            if n % 2 == 0:  # harvest falls in steps as the price rises, so every other try is a plain halving
                share = np.clip((lo[1] - (1.0 - near / 2) * budget) / max(lo[1] - hi[1], 1.0), 0.1, 0.9)
            price = lo[0] + share * (hi[0] - lo[0])
    return best


def solve_two_grids(track: Track, car: CarParams, soc0_j: float, price: float = 0.0, dv: float = 0.5, n_soc: int = 321):
    """The lap on a grid with n_soc charge levels, and the lap on half as many.

    The predicted lap time carries the blur of the grid at every step and converges slowly in this solver, while the
    lap itself does not (research log, 2026-12-23), so a lap is judged by whether two grids give the same lap time."""
    from .optimal import _attempt, dp_car, grid_with, start_at_slowest_point

    car = dp_car(car)
    track = start_at_slowest_point(track, car)
    laps = []
    for n in (n_soc // 2 + 1, n_soc):
        c = CompiledLegal(track, car, grid_with(car, dv, n), True)
        sol = find_price(lambda p: _attempt(c, car, track, float(soc0_j), p), car.harvest_per_lap_j, price)
        if sol is None:
            return None, None
        laps.append(sol)
        price = sol.harvest_price_s_per_j
    return laps[1], laps[0]


def two_grids_ok(sol, half) -> bool:
    """Legal, no charge borrowed, and within CONVERGED_S of the lap on the coarser grid."""
    from .strategy import CONVERGED_S, END_SHORT_J

    return (sol is not None and abs(sol.lap_time_sim_s - half.lap_time_sim_s) <= CONVERGED_S and sol.soc_end_j >= sol.soc0_j - END_SHORT_J
            and illegal_falls(sol.track, sol.car, sol.out, sol.car.power_fall_w_per_s)["illegal_runs"] == 0)


@lru_cache(maxsize=1)
def _gpu_kernel():
    import cupy as cp

    return cp.RawKernel(KERNEL_LEGAL, "dp_step_legal")


def illegal_falls(track: Track, car: CarParams, out: dict, rate_w_per_s: float, tol_w: float = 10e3,
                  start_cut_w: float = 0.0, min_run_s: float = 1.5) -> dict:
    """Full-throttle runs of a solved lap whose electrical power falls faster than the rule allows.

    Each point is compared with every point of the second before it, since the rule limits the fall in any 1 s; a fall
    already allowed point by point is allowed here. start_cut_w is the extra cut allowed from the first second of a run
    (C5.12.4: 150 kW)."""
    v, dt = np.asarray(out["v"]), np.asarray(out["dt"])
    power = np.asarray(out["deploy"]) / car.eta_deploy - np.asarray(out["harvest"]) * car.eta_harvest
    coasting = np.broadcast_to(np.asarray(out.get("coast", 0.0)) > 0.0, v.shape)
    flat_out = (np.roll(v, -1) < np.roll(braking_envelope(track, car), -1) - ENVELOPE_TOL) & ~coasting
    cap = mguk_cap_kmh(v * 3.6, car) / car.eta_deploy
    edge = np.diff(np.r_[0, flat_out.astype(int), 0])
    runs = illegal = 0
    worst = 0.0
    for i, j in zip(np.where(edge == 1)[0], np.where(edge == -1)[0]):
        if dt[i:j].sum() < min_run_s:
            continue
        runs += 1
        excess = 0.0
        t = np.cumsum(np.r_[0.0, dt[i:j - 1]])
        for m in range(1, j - i):
            if v[i + m] * 3.6 < EXEMPT_BELOW_KMH:
                continue
            ceiling = np.inf
            for b in range(m - 1, -1, -1):
                if t[m] - t[b] > 1.0 or v[i + b] * 3.6 < EXEMPT_BELOW_KMH:
                    break
                ceiling = min(ceiling, cap[i + b + 1])
                floor = min(power[i + b], ceiling) - rate_w_per_s * (t[m] - t[b]) - (start_cut_w if t[b] <= 1.0 else 0.0)
                if floor >= FREE_W:
                    excess = max(excess, floor - power[i + m])
        illegal += excess > tol_w
        worst = max(worst, excess)
    return {"runs": runs, "illegal_runs": illegal, "worst_excess_kw": worst / 1e3}
