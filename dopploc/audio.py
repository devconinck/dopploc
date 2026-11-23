"""Audio front end: decode, long-window spectrogram, Doppler-curve detection and measurement.

Pipeline: `load_audio` -> `compute_spectrogram` -> `detect_events` (or `measure_event` on a box
picked by eye) -> `EventMeasurement`s, plus `plot_spectrogram` for inspection.
CLI: ``python -m dopploc.audio <audiofile> [--out dir]``.
"""
from __future__ import annotations

import subprocess
from typing import Callable, Sequence

import numpy as np
import scipy.fft
from scipy.ndimage import uniform_filter1d
from scipy.optimize import least_squares

from .types import SPEED_OF_SOUND, EventMeasurement, Spectrogram

# ----------------------------------------------------------------------------- audio / STFT


def load_audio(path: str, sr: int = 2000) -> tuple[np.ndarray, int]:
    """Decode any audio/video file to mono float32 at `sr` Hz via ffmpeg (which anti-aliases)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False)
    except FileNotFoundError as e:
        raise RuntimeError("ffmpeg not found on PATH") from e
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"ffmpeg failed on {path}: {proc.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(proc.stdout, dtype=np.float32), sr


def compute_spectrogram(
    x: np.ndarray,
    sr: int,
    fmin: float = 40.0,
    fmax: float = 400.0,
    win_s: float = 4.0,
    hop_s: float = 0.5,
    zero_pad: int = 2,
    whiten_hz: float = 25.0,
) -> Spectrogram:
    """Hann STFT cropped to [fmin, fmax], in dB above the noise floor, clipped at >= 0.

    The floor is the per-bin median over time (removes stationary hum). If `whiten_hz` > 0 the
    per-frame median over ~`whiten_hz`-wide frequency blocks is subtracted as well, which removes
    broadband transients (cars, wind) while leaving narrowband tones untouched; 0 disables it.
    """
    nw, hop = int(round(win_s * sr)), int(round(hop_s * sr))
    nfft = nw * max(1, int(zero_pad))
    x = np.asarray(x, dtype=np.float32)
    if len(x) < nw:
        raise ValueError(f"audio shorter than one window ({win_s} s)")
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    band = (f >= fmin) & (f <= fmax)
    frames = np.lib.stride_tricks.sliding_window_view(x, nw)[::hop]
    w = np.hanning(nw).astype(np.float32)
    S = np.empty((int(band.sum()), len(frames)), dtype=np.float32)
    for i in range(0, len(frames), 256):  # chunked: bounded memory for hour-long files
        X = scipy.fft.rfft(frames[i : i + 256] * w, n=nfft, axis=1, workers=-1)[:, band]
        S[:, i : i + X.shape[0]] = (X.real**2 + X.imag**2).T
    np.log10(S + 1e-20, out=S)
    S *= 10.0
    S -= np.median(S, axis=1, keepdims=True)
    f = f[band]
    df = f[1] - f[0]
    nb = int(round(whiten_hz / df)) if whiten_hz > 0 else 0
    if 0 < nb and 2 * nb <= len(f):
        n_blk = len(f) // nb
        med = np.median(S[: n_blk * nb].reshape(n_blk, nb, -1), axis=1)  # (n_blk, nt)
        pos = (np.arange(len(f)) - (nb - 1) / 2) / nb  # fractional block index of every bin
        i0 = np.clip(np.floor(pos).astype(int), 0, n_blk - 2)
        a = np.clip(pos - i0, 0.0, 1.0).astype(np.float32)[:, None]
        S -= (1 - a) * med[i0] + a * med[i0 + 1]
    np.maximum(S, 0.0, out=S)
    t = (np.arange(len(frames)) * hop + nw / 2) / sr
    return Spectrogram(t=t, f=f, S=S)


# ----------------------------------------------------------------------------- Doppler model


def ideal_doppler_curve(t, t_cpa: float, f0: float, v: float, d: float, c: float = SPEED_OF_SOUND) -> np.ndarray:
    """Frequency heard at audio times `t` from a straight, constant-speed pass (retarded-time exact).

    `t_cpa` is the DELAYED CPA (the heard curve crosses f0 there), `d` the CPA slant distance.
    """
    tau = np.asarray(t, dtype=np.float64) - (t_cpa - d / c)  # heard time since true CPA
    k = c * c - v * v
    s = (c * c * tau - np.sqrt(c * c * v * v * tau * tau + k * d * d)) / k  # emission time since CPA
    v_r = v * v * s / np.sqrt(d * d + v * v * s * s)
    return f0 * c / (c + v_r)


def _fit_curve(
    t: np.ndarray, f: np.ndarray, c: float, profile: bool = True
) -> tuple[np.ndarray, float, list[np.ndarray]]:
    """Robust multi-start fit of (t_cpa, f0, v, d). Returns (params, robust rms [Hz], accepted profile fits)."""
    if len(t) > 400:
        idx = np.linspace(0, len(t) - 1, 400).astype(int)
        t, f = t[idx], f[idx]
    f_hi, f_lo = np.percentile(f, [97, 3])
    f_mid, span = 0.5 * (f_hi + f_lo), max(f_hi - f_lo, 1e-3)
    f_scale = 0.003 * f_mid
    lo = np.array([t[0] - 90.0, 0.6 * f_lo, 5.0, 10.0])
    hi = np.array([t[-1] + 90.0, 1.6 * f_hi, 0.9 * c, 30000.0])
    slope = max(span / max(t[-1] - t[0], 1.0) * 2.0, 1e-3)  # rough peak |df/dt|

    def resid(p, v=None):
        tc, f0, vv, dd = (p[0], p[1], v, p[2]) if v is not None else p
        return ideal_doppler_curve(t, tc, f0, vv, dd, c) - f

    def rms(sol):
        return float(np.sqrt(2.0 * sol.cost / len(t)))

    best = None
    # (f0, t_cpa) hypotheses: whole S visible / only the receding half / only the approaching half
    for f0_0, tc_0 in ((f_mid, t[np.argmin(np.abs(f - f_mid))]), (f_hi + 0.3 * span, t[0]), (f_lo - 0.3 * span, t[-1])):
        v_seen = c * span / (2.0 * f0_0)
        for v_0 in (1.1 * v_seen, 2.0 * v_seen):
            v_0 = float(np.clip(v_0, 15.0, 250.0))
            for d_mul in (0.5, 2.0):
                d_0 = float(np.clip(d_mul * f0_0 * v_0**2 / (c * slope), 30.0, 20000.0))
                p0 = np.clip([tc_0, f0_0, v_0, d_0], lo + 1e-6, hi - 1e-6)
                sol = least_squares(
                    resid, p0, bounds=(lo, hi), loss="soft_l1", f_scale=f_scale, x_scale=[10.0, 1.0, 10.0, 200.0]
                )
                if best is None or sol.cost < best.cost:
                    best = sol
    p, e_best = best.x, rms(best)
    accepted = [p]
    if profile:  # profile likelihood over v: which speeds explain the ridge about as well?
        thresh = 1.3 * e_best + 0.0015 * p[1]
        i3 = [0, 1, 3]
        for mults in (np.geomspace(1.0, 0.4, 9)[1:], np.geomspace(1.0, 2.5, 9)[1:]):
            q = p[i3]
            for m in mults:
                vv = float(p[2] * m)
                if not lo[2] <= vv <= hi[2]:
                    break
                sol = least_squares(
                    resid, q, bounds=(lo[i3], hi[i3]), loss="soft_l1", f_scale=f_scale,
                    x_scale=[10.0, 1.0, 200.0], kwargs={"v": vv},
                )  # fmt: skip
                if rms(sol) > thresh:
                    break
                q = sol.x
                accepted.append(np.array([q[0], q[1], vv, q[2]]))
    return p, e_best, accepted


def fit_event(spec: Spectrogram, ridge_t: np.ndarray, ridge_f: np.ndarray, c: float = SPEED_OF_SOUND) -> EventMeasurement:
    """Fit the ideal Doppler curve to a traced ridge; v/d ranges come from a profile over v and are
    never tighter than +/-20 % (v) and x0.6..x1.6 (d)."""
    ridge_t, ridge_f = np.asarray(ridge_t, dtype=np.float64), np.asarray(ridge_f, dtype=np.float64)
    if len(ridge_t) < 8:
        raise ValueError("ridge too short to fit")
    p, _, acc = _fit_curve(ridge_t, ridge_f, c)
    acc = np.array(acc)
    t_cpa, f0, v, d = (float(a) for a in p)
    hop = float(spec.t[1] - spec.t[0])
    return EventMeasurement(
        t_cpa=t_cpa,
        f0=f0,
        v=v,
        v_min=min(0.8 * v, float(acc[:, 2].min())),
        v_max=min(max(1.2 * v, float(acc[:, 2].max())), 0.95 * c),
        d=d,
        d_min=min(0.6 * d, float(acc[:, 3].min())),
        d_max=max(1.6 * d, float(acc[:, 3].max())),
        t_start=float(ridge_t[0]),
        t_end=float(ridge_t[-1]),
        ridge_t=ridge_t,
        ridge_f=ridge_f,
        t_cpa_tol=max(5.0, 2 * hop + float(np.abs(acc[:, 0] - t_cpa).max())),
        f0_tol_frac=max(0.02, float(np.abs(acc[:, 1] / f0 - 1.0).max())),
    )


# ----------------------------------------------------------------------------- ridge tracing

Guide = Callable[[np.ndarray], np.ndarray]


def _viterbi_ridge(
    spec: Spectrogram,
    t_start: float,
    t_end: float,
    f_lo: float,
    f_hi: float,
    max_slope: float,
    jump_penalty: float,
    guide: Guide | None = None,
    guide_bw: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Brightest smooth path through the box: returns (t, f, brightness dB), one point per frame."""
    df, hop = spec.f[1] - spec.f[0], spec.t[1] - spec.t[0]
    j0, j1 = np.searchsorted(spec.t, [t_start, t_end + 1e-9])
    i0, i1 = np.searchsorted(spec.f, [f_lo, f_hi + 1e-9])
    i0, i1 = max(i0 - 1, 0), min(i1 + 1, len(spec.f))  # one spare bin each side for interpolation
    if j1 - j0 < 2 or i1 - i0 < 3:
        raise ValueError("box is empty or too small")
    t, f = spec.t[j0:j1], spec.f[i0:i1]
    E = spec.S[i0:i1, j0:j1].astype(np.float32)
    nf, nt = E.shape
    em = E.copy()
    if guide is not None:
        em[np.abs(f[:, None] - np.asarray(guide(t))[None, :]) > guide_bw] = -1e6
    J = max(1, int(np.ceil(max_slope * hop / df)))
    pen = (jump_penalty * np.abs(np.arange(-J, J + 1))).astype(np.float32)
    back = np.zeros((nt, nf), dtype=np.int16)
    score = em[:, 0].copy()
    pad = np.full(nf + 2 * J, -np.inf, dtype=np.float32)
    rows = np.arange(nf)
    for k in range(1, nt):
        pad[J : J + nf] = score
        cand = np.lib.stride_tricks.sliding_window_view(pad, 2 * J + 1) - pen  # cand[i, m] = from bin i+m-J
        m = np.argmax(cand, axis=1)
        back[k] = m - J
        score = cand[rows, m] + em[:, k]
    path = np.empty(nt, dtype=int)
    path[-1] = int(np.argmax(score))
    for k in range(nt - 1, 0, -1):
        path[k - 1] = path[k] + back[k, path[k]]
    cols = np.arange(nt)
    pc = np.clip(path, 1, nf - 2)
    y0, y1, y2 = E[pc - 1, cols], E[pc, cols], E[pc + 1, cols]
    den = y0 - 2 * y1 + y2
    off = np.where(den < -1e-6, 0.5 * (y0 - y2) / np.where(den < -1e-6, den, 1.0), 0.0)
    return t, f[pc] + np.clip(off, -0.5, 0.5) * df, E[path, cols]


def _trim(
    t: np.ndarray, f: np.ndarray, b: np.ndarray, hop: float, trim_db: float, point_db: float,
    win_s: float = 8.0, max_gap_s: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Keep the brightest stretch whose `win_s`-mean brightness stays >= `trim_db` (dips shorter than
    `max_gap_s` are bridged), i.e. cut where the ridge fades into noise; then drop dim points."""
    sm = uniform_filter1d(b.astype(np.float64), max(1, int(round(win_s / hop))), mode="nearest")
    ok = np.flatnonzero(sm >= trim_db)
    if len(ok) == 0:
        return t[:0], f[:0], b[:0]
    runs = np.split(ok, np.flatnonzero(np.diff(ok) * hop > max_gap_s) + 1)
    best = max(runs, key=lambda r: b[r].sum())
    sl = slice(best[0], best[-1] + 1)
    keep = b[sl] >= point_db
    return t[sl][keep], f[sl][keep], b[sl][keep]


def trace_ridge(
    spec: Spectrogram,
    t_start: float,
    t_end: float,
    f_lo: float,
    f_hi: float,
    max_slope: float = 4.0,
    jump_penalty: float = 0.25,
    trim_db: float = 8.0,
    point_db: float = 5.0,
    guide: Guide | None = None,
    guide_bw: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Follow the brightest continuous ridge in a time/frequency box (Viterbi, sub-bin interpolation).

    `max_slope` [Hz/s] bounds the frame-to-frame jump, `jump_penalty` [dB per bin] enforces
    smoothness. Ends dimmer than `trim_db` (8 s mean) are cut and points below `point_db` dropped
    (0 disables both). `guide(t) -> f` optionally confines the search to +/-`guide_bw` Hz.
    """
    t, f, b = _viterbi_ridge(spec, t_start, t_end, f_lo, f_hi, max_slope, jump_penalty, guide, guide_bw)
    t, f, _ = _trim(t, f, b, float(spec.t[1] - spec.t[0]), trim_db, point_db)
    return t, f


def measure_event(
    spec: Spectrogram, t_start: float, t_end: float, f_lo: float, f_hi: float, c: float = SPEED_OF_SOUND, **trace_kw
) -> EventMeasurement:
    """Manual path: trace the ridge inside a hand-picked box and fit it."""
    return fit_event(spec, *trace_ridge(spec, t_start, t_end, f_lo, f_hi, **trace_kw), c=c)


# ----------------------------------------------------------------------------- automatic detection


def _descending_paths(
    spec: Spectrogram, min_snr_db: float, min_score: float, max_slope: float, persist_s: float
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Track-before-detect: local-alignment DP over non-ascending paths. Returns [(t, f, score)], best first."""
    df, hop = spec.f[1] - spec.f[0], spec.t[1] - spec.t[0]
    dec = max(1, int(round(0.25 / df)))  # work at ~0.25 Hz: enough for detection
    nf = len(spec.f) // dec
    N = spec.S[: nf * dec].reshape(nf, dec, -1).max(axis=1)
    f = spec.f[: nf * dec].reshape(nf, dec).mean(axis=1)
    cap = min_snr_db + 8.0
    N = np.minimum(N, cap)
    # stationary tones stay in one bin for a long time; a sliding Doppler curve does not
    G = N - 2.0 * uniform_filter1d(N, max(3, int(round(persist_s / hop))), axis=1, mode="nearest") - min_snr_db
    nt = G.shape[1]
    J = max(1, int(np.ceil(max_slope * hop / (df * dec))))
    offs = np.arange(-1, J + 1)  # predecessor bin offset: one bin of upward wiggle, J bins of descent
    pen = (0.15 * np.abs(offs)).astype(np.float32)
    H = np.zeros((nt, nf), dtype=np.float32)
    back = np.zeros((nt, nf), dtype=np.int8)
    root = np.zeros((nt, nf), dtype=np.int32)
    H[0] = np.maximum(G[:, 0], 0)
    root[0] = np.arange(nf)
    pad = np.full(nf + J + 1, -np.inf, dtype=np.float32)
    rows = np.arange(nf)
    for k in range(1, nt):
        pad[1 : nf + 1] = H[k - 1]
        cand = np.lib.stride_tricks.sliding_window_view(pad, J + 2) - pen  # cand[i, m] = from bin i+m-1
        m = np.argmax(cand, axis=1)
        prev = cand[rows, m]
        fresh = prev <= 0
        H[k] = np.maximum(np.where(fresh, 0.0, prev) + G[:, k], 0.0)
        back[k] = m - 1
        root[k] = np.where(fresh, k * nf + rows, root[k - 1][np.clip(rows + m - 1, 0, nf - 1)])
    kk, ii = np.nonzero(H >= min_score)
    if len(kk) == 0:
        return []
    order = np.argsort(-H[kk, ii])
    _, first = np.unique(root[kk, ii][order], return_index=True)  # best end cell per root
    paths = []
    for o in order[np.sort(first)]:
        k, i = int(kk[o]), int(ii[o])
        score, k_end, bins = float(H[k, i]), k, []
        while True:
            bins.append(i)
            if k == 0 or H[k, i] <= 0 or root[k, i] == k * nf + i:
                break
            i, k = i + int(back[k, i]), k - 1
        paths.append((spec.t[k : k_end + 1], f[np.array(bins[::-1])], score))
    return paths


def _same_aircraft(a: EventMeasurement, b: EventMeasurement, c: float) -> bool:
    """Harmonics (or duplicates) of one aircraft share t_cpa and the normalised curve shape f(t)/f0."""
    lo, hi = max(a.t_start, b.t_start), min(a.t_end, b.t_end)
    if hi - lo < 5.0 or abs(a.t_cpa - b.t_cpa) > a.t_cpa_tol + b.t_cpa_tol:
        return False
    t = np.linspace(lo, hi, 50)
    ra = ideal_doppler_curve(t, a.t_cpa, 1.0, a.v, a.d, c)
    rb = ideal_doppler_curve(t, b.t_cpa, 1.0, b.v, b.d, c)
    return float(np.median(np.abs(ra / rb - 1.0))) < 0.03


def _refine(
    spec: Spectrogram, pt: np.ndarray, pf: np.ndarray, max_slope: float, trim_db: float, point_db: float,
    extend_s: float, c: float, guide_bw: float = 2.5, step_s: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Re-trace a detected path at full resolution and grow it into its faint, flat tails.

    Each pass searches +/-`guide_bw` Hz around a guide: the current ridge where there is one, the
    ideal curve fitted to it (offset-matched at the ends) up to `step_s` beyond. Stops when the
    ridge no longer grows or `extend_s` is reached. Returns (t, f, brightness).
    """
    hop = float(spec.t[1] - spec.t[0])
    at, af = pt, pf
    t_min, t_max = pt[0] - extend_s, pt[-1] + extend_s
    for _ in range(int(np.ceil(extend_s / step_s)) + 1):
        p, _, _ = _fit_curve(at, af, c, profile=False)
        off0 = float(np.median(af[:6] - ideal_doppler_curve(at[:6], *p, c)))
        off1 = float(np.median(af[-6:] - ideal_doppler_curve(at[-6:], *p, c)))

        def guide(t, at=at, af=af, p=p, off0=off0, off1=off1):
            model = ideal_doppler_curve(t, *p, c)
            return np.where(t < at[0], model + off0, np.where(t > at[-1], model + off1, np.interp(t, at, af)))

        lo, hi = max(at[0] - step_s, t_min, spec.t[0]), min(at[-1] + step_s, t_max, spec.t[-1])
        g = guide(spec.t[(spec.t >= lo) & (spec.t <= hi)])
        rt, rf, rb = _viterbi_ridge(
            spec, lo, hi, max(g.min() - guide_bw, spec.f[0]), min(g.max() + guide_bw, spec.f[-1]), max_slope, 0.25,
            guide, guide_bw,
        )  # fmt: skip
        rt, rf, rb = _trim(rt, rf, rb, hop, trim_db, point_db)
        if len(rt) < 8:
            raise ValueError("ridge vanished")
        grew = rt[0] < at[0] - 2 * hop or rt[-1] > at[-1] + 2 * hop
        at, af = rt, rf
        if not grew:
            break
    return rt, rf, rb


def detect_events(
    spec: Spectrogram,
    min_duration_s: float = 20.0,
    min_snr_db: float = 4.0,
    min_score: float = 60.0,
    min_drop_frac: float = 0.06,
    max_fit_rms_frac: float = 0.015,
    v_range: tuple[float, float] = (25.0, 250.0),
    max_slope: float = 4.0,
    persist_s: float = 30.0,
    extend_s: float = 80.0,
    trim_db: float = 8.0,
    point_db: float = 5.0,
    c: float = SPEED_OF_SOUND,
    harmonics_out: list[list[float]] | None = None,
) -> list[EventMeasurement]:
    """Find flyover Doppler curves automatically; one event per aircraft, sorted by t_cpa.

    Sensitivity: `min_snr_db` (ridge brightness that counts as signal) and `min_score` (summed dB
    above that along a descending path) - lower both for fainter curves, at the cost of false
    positives. A ridge must last `min_duration_s`, drop by `min_drop_frac` of its frequency, fit
    the ideal curve to `max_fit_rms_frac`*f0 (median) and imply a speed within `v_range`. Tones
    that sit in one bin for ~`persist_s` are treated as stationary and ignored. Detected paths are
    grown up to `extend_s` into their tails while the 8 s mean brightness stays >= `trim_db`.
    Harmonics of one aircraft are merged, keeping the brightest ridge; if `harmonics_out` is a list
    it receives, per event, the f0 of every merged ridge.
    """
    hop = float(spec.t[1] - spec.t[0])
    found: list[tuple[float, EventMeasurement]] = []
    for pt, pf, _ in _descending_paths(spec, min_snr_db, min_score, max_slope, persist_s):
        if pt[-1] - pt[0] < 0.5 * min_duration_s or pf[0] - pf[-1] < min_drop_frac * pf.mean():
            continue
        tm, fm = pt[len(pt) // 2], pf[len(pf) // 2]
        if any(e.t_start <= tm <= e.t_end and abs(np.interp(tm, e.ridge_t, e.ridge_f) - fm) < 1.0 for _, e in found):
            continue  # fragment of a ridge that is already measured
        try:
            rt, rf, rb = _refine(spec, pt, pf, max_slope, trim_db, point_db, extend_s, c)
            if rt[-1] - rt[0] < min_duration_s or len(rt) < 0.5 * (rt[-1] - rt[0]) / hop:
                continue
            ev = fit_event(spec, rt, rf, c)
        except ValueError:
            continue
        model = ideal_doppler_curve(rt, ev.t_cpa, ev.f0, ev.v, ev.d, c)
        rms = float(np.sqrt(np.median((model - rf) ** 2)))
        if (
            rms > max_fit_rms_frac * ev.f0
            or not v_range[0] <= ev.v <= v_range[1]
            or model[0] - model[-1] < min_drop_frac * ev.f0
        ):
            continue
        found.append((float(rb.sum()), ev))
    groups: list[list[tuple[float, EventMeasurement]]] = []
    for item in sorted(found, key=lambda x: -x[0]):  # strongest first: it represents its group
        for g in groups:
            if _same_aircraft(g[0][1], item[1], c):
                g.append(item)
                break
        else:
            groups.append([item])
    groups.sort(key=lambda g: g[0][1].t_cpa)
    if harmonics_out is not None:
        harmonics_out[:] = [sorted(round(e.f0, 2) for _, e in g) for g in groups]
    return [g[0][1] for g in groups]


# ----------------------------------------------------------------------------- plotting / CLI


def plot_spectrogram(
    spec: Spectrogram,
    events: Sequence[EventMeasurement] | None = None,
    curves: Sequence[tuple[np.ndarray, np.ndarray, str]] | None = None,
    path: str | None = None,
    t_range: tuple[float, float] | None = None,
    f_range: tuple[float, float] | None = None,
    vmax: float = 15.0,
    show_ridge: bool = False,
):
    """Render the spectrogram (PNG if `path`), overlaying fitted ideal curves for `events` and
    arbitrary `curves` = [(t, f, label), ...]. Returns the matplotlib Figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0, t1 = t_range or (spec.t[0], spec.t[-1])
    f0, f1 = f_range or (spec.f[0], spec.f[-1])
    j0, j1 = np.searchsorted(spec.t, [t0, t1])
    i0, i1 = np.searchsorted(spec.f, [f0, f1])
    j0, i0 = min(j0, len(spec.t) - 2), min(i0, len(spec.f) - 2)
    j1, i1 = min(max(j1, j0 + 2), len(spec.t)), min(max(i1, i0 + 2), len(spec.f))
    fig, ax = plt.subplots(figsize=(16, 7), dpi=100)
    hop, df = spec.t[1] - spec.t[0], spec.f[1] - spec.f[0]
    ax.imshow(
        spec.S[i0:i1, j0:j1], origin="lower", aspect="auto", cmap="magma", vmin=0.0, vmax=vmax, interpolation="nearest",
        extent=(spec.t[j0] - hop / 2, spec.t[j1 - 1] + hop / 2, spec.f[i0] - df / 2, spec.f[i1 - 1] + df / 2),
    )  # fmt: skip
    for n, ev in enumerate(events or ()):
        if ev.t_end < t0 or ev.t_start > t1:
            continue
        tt = np.linspace(ev.t_start, ev.t_end, 200)
        if show_ridge and len(ev.ridge_t):
            ax.plot(ev.ridge_t, ev.ridge_f, ".", color="lime", ms=2, alpha=0.6)
        ax.plot(tt, ideal_doppler_curve(tt, ev.t_cpa, ev.f0, ev.v, ev.d), "--", color="cyan", lw=1.0)
        ax.plot([ev.t_cpa], [ev.f0], "+", color="cyan", ms=10)
        ax.annotate(
            f"#{n} {ev.f0:.1f} Hz, {ev.v:.0f} m/s", (ev.t_cpa, ev.f0), xytext=(6, 6), textcoords="offset points",
            color="cyan", fontsize=10, clip_on=True,
        )  # fmt: skip
    for ct, cf, label in curves or ():
        ax.plot(ct, cf, "-", lw=1.0, label=label)
    if curves:
        ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(t0, t1)
    ax.set_ylim(f0, f1)
    ax.set_xlabel("audio time [s]")
    ax.set_ylabel("frequency [Hz]")
    fig.tight_layout()
    if path:
        fig.savefig(path)
        plt.close(fig)
    return fig


def _event_dict(ev: EventMeasurement, harmonics: list[float]) -> dict:
    keys = ("t_cpa", "f0", "v", "v_min", "v_max", "d", "d_min", "d_max", "t_start", "t_end", "t_cpa_tol", "f0_tol_frac")
    out = {k: round(float(getattr(ev, k)), 3) for k in keys}
    out["grouped_f0"] = harmonics
    return out


def main(argv: Sequence[str] | None = None) -> None:
    import argparse
    import json
    import os

    ap = argparse.ArgumentParser(description="Detect aircraft Doppler curves in an audio file.")
    ap.add_argument("audio")
    ap.add_argument("--out", default="out/audio", help="directory for PNGs")
    ap.add_argument("--min-snr-db", type=float, default=None)
    ap.add_argument("--min-score", type=float, default=None)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    spec = compute_spectrogram(*load_audio(args.audio))
    kw = {k: v for k, v in (("min_snr_db", args.min_snr_db), ("min_score", args.min_score)) if v is not None}
    harmonics: list[list[float]] = []
    events = detect_events(spec, harmonics_out=harmonics, **kw)
    print(json.dumps([_event_dict(ev, h) for ev, h in zip(events, harmonics)], indent=1))
    plot_spectrogram(spec, events, path=os.path.join(args.out, "overview.png"), f_range=(spec.f[0], min(spec.f[-1], 320.0)))
    for n, ev in enumerate(events):
        lo, hi = float(ev.ridge_f.min()), float(ev.ridge_f.max())
        plot_spectrogram(
            spec, events, path=os.path.join(args.out, f"event_{n:02d}_t{ev.t_cpa:.0f}.png"), show_ridge=True,
            t_range=(ev.t_start - 30, ev.t_end + 30), f_range=(max(spec.f[0], lo - 25), min(spec.f[-1], 2 * hi + 25)),
        )  # fmt: skip


if __name__ == "__main__":
    main()
