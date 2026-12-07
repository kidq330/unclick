"""Remove the metronome from the rehearsal recording.

Stage 1 (calibrate2.py, once per recording chain): learn the click's step
         response from clean clicks -> a model in models/
Stage 2: find every click, fit its edge times to a fraction of a sample and
         subtract the modelled waveform (removes the click itself, ~25 dB).
Stage 3: the lossy codec left a noise burst under every click that cannot be
         predicted; attenuate it with a spectral gain confined to the click
         frames, leaving music that is louder than that noise alone.

usage: pipeline.py in.wav out.wav model.npz [debug_dir [intro_end_seconds]]

For a new recording use remove_click.py: it picks the model, the music-free
clicks and the lossy/lossless settings itself and calls process() below.
"""
import multiprocessing
import os
import sys
import numpy as np
import soundfile as sf
from scipy import signal, ndimage
from clickmodel import UP, K, click_edges, render

SR = 48000
INTRO_END = 9.0          # default: clicks before this time (s) have no music under them
NMIN, NMAX = [8, 16], [19, 38]      # plausible pulse counts per click class (normal, accent)
LW = 257                 # whitening filter length
C = LW // 2
PAD = K + C + 8
FINE = np.arange(-8.0, 8.01, 0.25)   # onset offsets (samples) tried against side minima of the fit
NF, HOP = 1024, 128      # stage-3 STFT
FTOP = float(os.environ.get("FTOP", 19000))   # the music has nothing above this (Vorbis low-pass); set FTOP=24001 for lossless sources
PRE, POST = 200, 250     # codec pre-/post-echo around a burst (samples)
BETA, EXPO, TINST = 2.0, 0.5, 2.5
NOISE_MIN = 2            # music-free clicks of a class needed to measure its noise profile when a library profile is at hand


# --------------------------------------------------------------------------
# stage 2: detection, fitting, subtraction
# --------------------------------------------------------------------------
def design_whitener(f, psd, lo, hi, smooth):
    """Linear-phase FIR with magnitude 1/sqrt(psd) between lo and hi Hz."""
    psd = np.exp(signal.savgol_filter(np.log(psd + 1e-14), smooth, 2))
    resp = 1 / np.sqrt(psd)
    resp[(f < lo) | (f > hi)] = 0
    return signal.firwin2(LW, f, resp / resp.max(), fs=SR)


def whitener(y):
    """Flattens the long-term (click-robust, median) music spectrum, 400 Hz..16 kHz."""
    f, _, Z = signal.stft(y, SR, nperseg=1024, noverlap=512)
    return design_whitener(f, np.median(np.abs(Z) ** 2, axis=1), 400, 16000, 31)


class Fitter:
    def __init__(self, y, model):
        self.knots, self.g = model["knots"], model["g"]
        self.P, self.W, self.amp = model["P"], model["W"], model["amp"]
        self.y = y
        w = whitener(y)
        self.yw = np.convolve(y, w, mode="same")
        self.tw = np.arange(-PAD * UP, PAD * UP + 1) / UP
        self.gw = self.whiten_g(w)

    def whiten_g(self, w):
        """Step response after the whitening filter, on the fine grid."""
        gw = np.zeros(len(self.tw))
        for k in range(LW):
            gw += w[k] * np.interp(self.tw - (k - C), self.knots, self.g, left=0.0, right=0.0)
        gw[0] = gw[-1] = 0.0
        return gw

    def rw(self, times, signs, n0, n1):
        return render(self.tw, self.gw, times, signs, n0, n1)

    def scores(self):
        """Matched filter per class on NMIN pulses: fitted click level at every sample (1 = the model's level)."""
        det = []
        for cls in (0, 1):
            T, S = click_edges(float(PAD), NMIN[cls], self.W[cls], self.P[cls], self.W[cls])
            L = int(PAD + NMIN[cls] * self.P[cls] + PAD)
            tm = self.rw(T, S * self.amp[cls], 0, L)
            det.append(signal.correlate(self.yw, tm, mode="valid", method="fft") / (tm @ tm))
        n = min(len(det[0]), len(det[1]))
        return det[0][:n], det[1][:n]

    def detect(self):
        """-> (sample index, class) of each click, and the score they were picked from."""
        d0, d1 = self.scores()
        score = np.maximum(d0, d1)
        pk, _ = signal.find_peaks(score, height=0.5, distance=int(0.1 * SR))
        return pk, (d1[pk] > d0[pk]).astype(int), score

    def rescale(self, a):
        """Multiply the click level of the model by a."""
        self.g = self.g * a
        self.gw = self.gw * a

    def fit(self, n_int, cls, w=None):
        """Fit one click near sample n_int. w: optional whitening filter matched to
        the local music (+ codec noise) spectrum; default is the global one."""
        Pc, Wc, ac = self.P[cls], self.W[cls], self.amp[cls]
        t0 = float(n_int + PAD)
        jmax = NMAX[cls] - NMIN[cls]
        n0 = int(t0 - jmax * Pc) - PAD - 8
        n1 = int(t0 + NMAX[cls] * Pc + 2 * PAD)
        if w is None:
            seg, gw = self.yw[n0:n1], self.gw
        else:
            seg, gw = np.convolve(self.y[n0 - C: n1 + C], w, mode="valid"), self.whiten_g(w)

        def rw(times, signs, a, b):
            return render(self.tw, gw, times, signs, a, b)

        def best_shift(t, npulse, wl):
            """Offset (samples) that fits the burst best: searched around the current onset and around
            half a period either side of it, each basin polished before they are compared.
            Half a period: under loud music the matched filter can lock there (W = P/2, so the shifted
            train is the inverted one, and the whitened edges ring fast enough to still correlate).
            Polishing: with a lossless source the whitened minima are narrower than the grid step."""
            T, S = click_edges(t, npulse, wl, Pc, Wc)
            S = S * ac
            best = (np.inf, 0.0)
            for base in (0.0, -Wc, Wc):
                d = base + FINE[int(np.argmin([np.sum((seg - rw(T + q, S, n0, n1)) ** 2) for q in base + FINE]))]
                for _ in range(5):
                    m = rw(T + d, S, n0, n1)
                    dm = (rw(T + d + 0.02, S, n0, n1) - m) / 0.02
                    step = float(np.clip(dm @ (seg - m) / (dm @ dm), -0.25, 0.25))
                    d += step
                    if abs(step) < 1e-3:
                        break
                cost = np.sum((seg - rw(T + d, S, n0, n1)) ** 2)
                if cost < best[0]:
                    best = (cost, d)
            return best[1]

        # 1. sub-sample timing from NMIN pulses somewhere inside the burst (the
        #    matched filter is ambiguous by whole periods: any NMIN-pulse stretch fits).
        #    The whitened edges ring, so the cost has side minima a few samples off
        #    the true one: coarse search first, then Gauss-Newton
        t0 += best_shift(t0, NMIN[cls], Wc)
        nA, nB = int(t0 - 24) - n0, int(t0 + (NMIN[cls] - 1) * Pc + Wc + 24) - n0
        for _ in range(6):
            T, S = click_edges(t0, NMIN[cls], Wc, Pc, Wc)
            m = rw(T, S * ac, n0, n1)[nA:nB]
            T2, _ = click_edges(t0 + 0.02, NMIN[cls], Wc, Pc, Wc)
            dm = (rw(T2, S * ac, n0, n1)[nA:nB] - m) / 0.02
            step = dm @ (seg[nA:nB] - m) / (dm @ dm)
            t0 += np.clip(step, -1, 1)
            if abs(step) < 1e-4:
                break

        for attempt in range(3):
            # 2a. where does the burst start?  prepend whole pulses while they explain energy
            T, S = click_edges(t0, NMIN[cls], Wc, Pc, Wc)
            R = seg - rw(T, S * ac, n0, n1)
            costs = [R @ R]
            Rj = R
            for j in range(1, jmax + 1):
                Tj, Sj = click_edges(t0 - j * Pc, 1, Wc, Pc, Wc)
                Rj = Rj - rw(Tj, Sj * ac, n0, n1)
                costs.append(Rj @ Rj)
            j = int(np.argmin(costs))
            t0 -= j * Pc
            nbase = NMIN[cls] + j

            # 2b. where does it stop?  hypotheses: n pulses, the last one cut to width wl
            T, S = click_edges(t0, nbase, Wc, Pc, Wc)
            R = seg - rw(T, S * ac, n0, n1)
            best = (R @ R, nbase, Wc)
            wl_grid = np.arange(0.5, Wc, 0.25)
            for npulse in range(nbase + 1, NMAX[cls] + 1):
                r_t = t0 + (npulse - 1) * Pc
                Rr = R - rw([r_t], [ac], n0, n1)             # rise of this pulse added
                a = int(r_t - PAD) - n0
                b = int(r_t + Wc + PAD) - n0
                base = Rr @ Rr
                for wl in wl_grid:
                    fm = rw([r_t + wl], [-ac], a + n0, b + n0)
                    cost = base - 2 * (Rr[a:b] @ fm) + fm @ fm
                    if cost < best[0]:
                        best = (cost, npulse, wl)
                R = Rr - rw([r_t + Wc], [-ac], n0, n1)       # full pulse, carry on
                cost = R @ R
                if cost < best[0]:
                    best = (cost, npulse, Wc)
            _, npulse, wl = best

            # 3. joint refinement of onset and last-pulse width
            for _ in range(8):
                T, S = click_edges(t0, npulse, wl, Pc, Wc)
                m = rw(T, S * ac, n0, n1)
                T2, _ = click_edges(t0 + 0.02, npulse, wl, Pc, Wc)
                cols = [(rw(T2, S * ac, n0, n1) - m) / 0.02]
                free_wl = wl < Wc - 1e-9
                if free_wl:
                    T3, _ = click_edges(t0, npulse, wl + 0.02, Pc, Wc)
                    cols.append((rw(T3, S * ac, n0, n1) - m) / 0.02)
                delta, *_ = np.linalg.lstsq(np.stack(cols, axis=1), seg - m, rcond=None)
                t0 += np.clip(delta[0], -0.5, 0.5)
                if free_wl:
                    wl = float(np.clip(wl + np.clip(delta[1], -0.5, 0.5), 0.05, Wc))
                if np.abs(delta).max() < 1e-4:
                    break
            # side-minimum check with the whole burst; if it moves, redo the burst limits
            d = best_shift(t0, npulse, wl)
            if abs(d) < 1.0 or attempt == 2:
                break
            t0 += d
        T, S = click_edges(t0, npulse, wl, Pc, Wc)
        m = rw(T, S * ac, n0, n1)
        return dict(t0=t0, n=npulse, wlast=wl, cls=cls, gain=(m @ seg) / (m @ m),
                    snr=10 * np.log10((m @ m) / ((seg - m) @ (seg - m))))

    def synth(self, clicks, length):
        """Full-band waveform (including the slow AC-coupling tail) of all clicks."""
        return synth_clicks(dict(knots=self.knots, g=self.g, P=self.P, W=self.W, amp=self.amp), clicks, length)


def synth_clicks(model, clicks, length):
    out = np.zeros(length)
    knots = model["knots"]
    for c in clicks:
        T, S = click_edges(c["t0"], c["n"], c["wlast"], model["P"][c["cls"]], model["W"][c["cls"]])
        n0 = int(c["t0"] + knots[0]) - 1
        n1 = min(int(T.max() + knots[-1]) + 2, length)
        out[n0:n1] += render(knots, model["g"], T, S * model["amp"][c["cls"]], n0, n1)
    return out


# --------------------------------------------------------------------------
# stage 3: residual codec noise
# --------------------------------------------------------------------------
_win = signal.get_window("hann", NF)
_cw2 = np.concatenate([[0], np.cumsum(_win ** 2 / (_win ** 2).sum())])


def frame_fraction(m, a, b):
    """Share of STFT frame m's window energy that falls inside samples [a, b)."""
    s = m * HOP - NF // 2                # scipy stft frame m is centred on sample m*HOP
    lo = np.clip(np.floor(a) - s, 0, NF).astype(int)
    hi = np.clip(np.ceil(b) - s, 0, NF).astype(int)
    return _cw2[hi] - _cw2[lo]


def click_frames(a, b, qmin):
    ms = np.arange(int((a - NF // 2) // HOP), int((b + NF // 2) // HOP) + 2)
    q = frame_fraction(ms, a, b)
    return ms[q > qmin], q[q > qmin]


def intro_ranges(intro):
    """intro: end of the music-free stretch in seconds, or (start, end), or a list of (start, end)."""
    if np.isscalar(intro):
        return [(0.0, float(intro))]
    if len(intro) and np.isscalar(intro[0]):
        return [tuple(intro)]
    return [tuple(r) for r in intro]


def clean_clicks(t0, tend, intro):
    """Clicks with no music under them (see intro_ranges for the forms intro can take)."""
    m = np.zeros(len(t0), bool)
    for a, b in intro_ranges(intro):
        m |= (t0 - PRE >= a * SR) & (tend + POST < b * SR)
    return m


def parse_intro(text):
    """'9.0' -> 9.0;  '2.9:5.5' -> (2.9, 5.5);  '2.9:5.5,60:61.2' -> [(2.9, 5.5), (60.0, 61.2)]"""
    r = [[float(p) for p in part.split(":")] for part in text.split(",")]
    if len(r) > 1:
        return [tuple(v) for v in r]
    return r[0][0] if len(r[0]) == 1 else tuple(r[0])


def noise_profile(Pw, t0, tend, cls, intro_end=INTRO_END, fallback=None):
    """Per-class spectrum of the noise burst, from the music-free clicks.
    fallback: profile of another recording made through the same chain, already scaled to this
    recording's click level. A class with fewer than NOISE_MIN music-free clicks takes it, matched
    in level (1-16 kHz) to the classes that could be measured here."""
    clean = clean_clicks(t0, tend, intro_end)
    floor = floor_profile(Pw, t0, tend, clean)
    N = np.zeros((2, Pw.shape[0]))
    own = []
    for c in (0, 1):
        idx = np.nonzero(clean & (cls == c))[0]
        if len(idx) < (1 if fallback is None else NOISE_MIN):
            continue
        num, den, qsum = 0.0, 0.0, 0.0
        for i in idx:
            ms, q = click_frames(t0[i] - PRE, tend[i] + POST, 0.2)
            num = num + (Pw[:, ms] * q).sum(axis=1)
            den += (q ** 2).sum()
            qsum += q.sum()
        # a frame holds the share q of the burst noise but all of the floor: sum(P q) = N sum(q^2) + floor sum(q)
        N[c] = np.maximum(np.exp(signal.savgol_filter(np.log(signal.medfilt(num / den, 5) + 1e-16), 15, 2)) - floor * qsum / den, 0.0)
        own.append(c)
    if fallback is not None and len(own) < 2:
        f = np.arange(Pw.shape[0]) * SR / NF
        fb = (f >= 1000) & (f < 16000)
        scale = N[own][:, fb].sum() / fallback[own][:, fb].sum() if own else 1.0
        for c in (0, 1):
            if c not in own:
                N[c] = fallback[c] * scale
    return N


def floor_profile(Pw, t0, tend, clean):
    """The recording's own floor. clean: mask of the music-free clicks. From the gaps between
    neighbouring music-free clicks; with fewer than three such gaps, from the 20..75 ms before
    each music-free click."""
    idx = np.nonzero(clean)[0]
    if len(idx) == 0:
        return np.zeros(Pw.shape[0])
    gaps = [np.arange(int((tend[i] + POST + NF) // HOP) + 2, int((t0[i + 1] - PRE - NF) // HOP) - 1)
            for i in idx if i + 1 < len(clean) and clean[i + 1]]
    if len(gaps) < 3:
        m0 = [int((t0[i] - PRE) // HOP) - 8 for i in idx]
        gaps = [np.arange(max(m - 20, 0), max(m, 1)) for m in m0]
    return np.median(Pw[:, np.concatenate(gaps)], axis=1)


def neighbours(Pw, ms, nb):
    """Mean power over the nb frames before and after a click's frames (one side only at the file edges)."""
    sides = [Pw[:, max(ms[0] - nb, 0): ms[0]], Pw[:, ms[-1] + 1: ms[-1] + 1 + nb]]
    return np.mean([s.mean(axis=1) for s in sides if s.shape[1]], axis=0)


def suppress_noise(r, t0, tend, cls, beta=BETA, expo=EXPO, tinst=TINST, intro_end=INTRO_END, noise=None, noise_lib=None, info=None):
    """noise: per-class noise spectrum to use as it is. noise_lib: library profile for the classes
    that have too few music-free clicks here (see noise_profile). info: dict that receives the profile used."""
    f, _, Z = signal.stft(r, SR, window=_win, nperseg=NF, noverlap=NF - HOP)
    Pw = np.abs(Z) ** 2
    N = noise_profile(Pw, t0, tend, cls, intro_end, noise_lib) if noise is None else noise
    if info is not None:
        info["noise"] = N
    G = np.ones_like(Pw)
    NB = 4
    for i in range(len(t0)):
        ms, q = click_frames(t0[i] - PRE, tend[i] + POST, 1e-3)
        Nf = beta * N[cls[i]][:, None] * q[None, :]
        # music estimate 1: the frames just before and after the click
        M_nb = ndimage.uniform_filter1d(neighbours(Pw, ms, NB), 3)[:, None]
        # music estimate 2: the frame itself where it clearly exceeds the noise
        # (both smoothed the same way: 5 bins x 3 frames)
        S = ndimage.uniform_filter(Pw[:, ms[0] - 1: ms[-1] + 2], size=(5, 3))[:, 1:-1]
        qs = np.convolve(np.concatenate([[0.0], q, [0.0]]), np.ones(3) / 3, mode="same")[1:-1]
        M_inst = np.maximum(S - tinst * beta * N[cls[i]][:, None] * np.maximum(q, qs)[None, :], 0.0)
        M = np.maximum(M_nb, M_inst)
        M[f > FTOP] = 0.0
        G[:, ms] = np.minimum(G[:, ms], (M / (M + Nf + 1e-30)) ** expo)
    _, out = signal.istft(Z * G, SR, window=_win, nperseg=NF, noverlap=NF - HOP)
    return out[: len(r)]


# --------------------------------------------------------------------------
def click_arrays(clicks, model):
    t0 = np.array([c["t0"] for c in clicks])
    cls = np.array([c["cls"] for c in clicks])
    n = np.array([c["n"] for c in clicks])
    wl = np.array([c["wlast"] for c in clicks])
    return t0, t0 + (n - 1) * model["P"][cls] + wl, cls


_WORKER = None


def _worker_init(ypad, model):
    global _WORKER
    _WORKER = Fitter(ypad, model)


def _worker_fit(job):
    return _WORKER.fit(*job)


def process(y, model, verbose=True, passes=2, intro_end=INTRO_END, noise=None, noise_lib=None, workers=1, **s3):
    """y: mono float64 (non-silent part). Returns dict with the cleaned signal and diagnostics.
    workers > 1 fits the clicks in that many processes (same result, each click is fitted on its own)."""
    ypad = np.concatenate([y, np.zeros(SR)])
    fitter = Fitter(ypad, model)
    pool = multiprocessing.get_context("spawn").Pool(workers, _worker_init, (ypad, model)) if workers > 1 else None
    try:
        def fit_all(jobs):
            return pool.map(_worker_fit, jobs, chunksize=4) if pool else [fitter.fit(*j) for j in jobs]

        pk, cls_pk, score = fitter.detect()
        clicks = fit_all([(int(p), int(c)) for p, c in zip(pk, cls_pk)])
        for _ in range(passes - 1):
            # refit with a whitening filter matched to what surrounds each click:
            # the music just before/after it plus the codec noise under it
            t0, tend, cls = click_arrays(clicks, model)
            stage2 = y - fitter.synth(clicks, len(ypad))[: len(y)]
            f, _, Z = signal.stft(stage2, SR, window=_win, nperseg=NF, noverlap=NF - HOP)
            Pw = np.abs(Z) ** 2
            N = noise_profile(Pw, t0, tend, cls, intro_end, noise_lib) if noise is None else noise
            jobs = []
            for i, c in enumerate(clicks):
                ms, _ = click_frames(t0[i] - PRE, tend[i] + POST, 1e-3)
                w = design_whitener(f, neighbours(Pw, ms, 24) + N[cls[i]], 300, 19500, 9)
                jobs.append((int(c["t0"]) - PAD, c["cls"], w))
            clicks = fit_all(jobs)
    finally:
        if pool:
            pool.close()
            pool.join()
    click_wave = fitter.synth(clicks, len(ypad))[: len(y)]
    stage2 = y - click_wave
    t0, tend, cls = click_arrays(clicks, model)
    n = np.array([c["n"] for c in clicks])
    wl = np.array([c["wlast"] for c in clicks])
    info = {}
    out = suppress_noise(stage2, t0, tend, cls, intro_end=intro_end, noise=noise, noise_lib=noise_lib, info=info, **s3)
    if verbose:
        d = np.diff(t0) / SR
        print(f"clicks found: {len(t0)} ({cls.sum()} accents), first {t0[0]/SR:.3f} s, last {t0[-1]/SR:.3f} s")
        print(f"click spacing: min {d.min():.4f}  median {np.median(d):.4f}  max {d.max():.4f} s  (-> {60/np.median(d):.2f} BPM)")
        print("detection score min/median:", np.round([score[pk].min(), np.median(score[pk])], 3),
              "| burst length ms min/max:", np.round([(tend - t0).min() / SR * 1e3, (tend - t0).max() / SR * 1e3], 2))
    return dict(out=out, stage2=stage2, click_wave=click_wave, t0=t0, tend=tend, cls=cls, n=n, wlast=wl,
                snr=np.array([c["snr"] for c in clicks]), gain=np.array([c["gain"] for c in clicks]),
                noise=info["noise"], score=score[pk])


def load_mono(path):
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    assert sr == SR
    assert np.abs(x[:, 0] - x.mean(axis=1)).max() < 1e-6, "expected identical channels"
    y = x[:, 0]
    nend = np.nonzero(np.abs(y) > 1e-7)[0][-1] + 1      # the file ends in digital silence
    return y, nend, x.shape[1]


if __name__ == "__main__":
    src, dst, model_path = sys.argv[1:4]
    y, nend, nch = load_mono(src)
    intro_end = parse_intro(sys.argv[5]) if len(sys.argv) > 5 else INTRO_END
    res = process(y[:nend], dict(np.load(model_path)), intro_end=intro_end)
    full = np.zeros(len(y))
    full[:nend] = res["out"]
    sf.write(dst, np.repeat(full[:, None], nch, axis=1), SR, subtype="FLOAT")
    if len(sys.argv) > 4:
        np.savez(f"{sys.argv[4]}/result.npz", **res)
    print("peak of output:", np.abs(full).max())
