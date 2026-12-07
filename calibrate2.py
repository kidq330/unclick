"""Estimate the click system's step response from the clean intro clicks.

Works for any recording made with the same metronome: the initial edge times
come from fitting an existing model, scaled to the new click level. (The first
model was bootstrapped from threshold crossings by legacy/calibrate.py.)

usage: calibrate2.py in.wav init_model.npz t_start t_end out_model.npz [plot.png]
       (t_start..t_end: the stretch, in seconds, with clicks but no music)

remove_click.py calls calibrate() itself when no stored model fits a recording.
"""
import sys
import numpy as np
from scipy import sparse, optimize
import pipeline as pl
from clickmodel import UP, K, click_edges, render


def calibrate(y, init, ta, tb, plot=None, log=print):
    """y: mono signal; init: model dict to start from; ta..tb: music-free stretch in seconds.
    Returns (model dict, stats dict)."""
    sr = pl.SR
    NA, NB = int(ta * sr), int(tb * sr)
    init = dict(init)
    knots = init["knots"]
    nk = len(knots)

    # ---- initial clicks: fit the old model, after matching its level to this recording
    fitter = pl.Fitter(np.concatenate([y, np.zeros(sr)]), init)
    pk, cls_pk, _ = fitter.detect()
    sel = (pk > NA) & (pk + 1600 < NB)
    gain = np.median([fitter.fit(int(p), int(c))["gain"] for p, c in zip(pk[sel], cls_pk[sel])])
    log(f"click level relative to the initial model: {gain:.4f}")
    init["g"] = init["g"] * gain
    fitter = pl.Fitter(np.concatenate([y, np.zeros(sr)]), init)
    clicks = [fitter.fit(int(p), int(c)) for p, c in zip(pk[sel], cls_pk[sel])]
    clicks = [dict(t0=c["t0"], n=c["n"], wlast=c["wlast"], cls=c["cls"]) for c in clicks]
    log(len(clicks), "clean clicks, classes", [c["cls"] for c in clicks], " gains after scaling", np.round([fitter.fit(int(p), int(c))["gain"] for p, c in zip(pk[sel], cls_pk[sel])], 4))
    P, W, amp = init["P"].copy(), init["W"].copy(), init["amp"].copy()

    def all_edges(clicks, P, W, amp):
        T, S = [], []
        for c in clicks:
            t, s = click_edges(c["t0"], c["n"], min(c["wlast"], W[c["cls"]]), P[c["cls"]], W[c["cls"]])
            T.append(t); S.append(s * amp[c["cls"]])
        return np.concatenate(T), np.concatenate(S)


    def solve_g(T, S):
        rows, cols, vals = [], [], []
        n = np.arange(NA, NB, dtype=np.float64)
        for e, s in zip(T, S):
            a = max(int(np.ceil(e + knots[0])), NA) - NA
            b = min(int(np.floor(e + knots[-1])) + 1, NB) - NA
            tau = n[a:b] - e
            i = np.clip(np.searchsorted(knots, tau, side="right") - 1, 0, nk - 2)
            fr = (tau - knots[i]) / (knots[i + 1] - knots[i])
            r = np.arange(a, b)
            rows += [r, r]; cols += [i, i + 1]; vals += [s * (1 - fr), s * fr]
        A = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(NB - NA, nk)).tocsr()
        A = A[:, 1:-1]                      # g = 0 at both ends
        AtA = (A.T @ A).toarray()
        Atb = A.T @ y[NA:NB]
        # smoothness: 4th difference on the fine part, 2nd difference along the tail
        nf = 2 * K * UP + 1
        D4 = sparse.diags([1, -4, 6, -4, 1], [0, 1, 2, 3, 4], shape=(nf - 4, nk)).tocsr()[:, 1:-1]
        D2 = sparse.diags([1, -2, 1], [0, 1, 2], shape=(nk - 2, nk)).tocsr()[nf:, 1:-1]
        AtA += 1e3 * (D4.T @ D4).toarray() + 1e2 * (D2.T @ D2).toarray()
        g = np.zeros(nk)
        g[1:-1] = np.linalg.solve(AtA, Atb)
        return g


    def model(g, clicks, P, W, amp):
        T, S = all_edges(clicks, P, W, amp)
        return render(knots, g, T, S, NA, NB)


    # rows used for the timing refinement: around the bursts only
    mask = np.zeros(NB - NA, bool)
    for c in clicks:
        mask[max(int(c["t0"]) - 150 - NA, 0): int(c["t0"]) + 1400 - NA] = True


    # the unknowns are offsets from the current estimate, in units that make a finite-difference
    # step of 0.01 sensible: 1 sample for onsets and last widths, 0.01 sample for P and W, 1 % for amp
    def unpack(v, clicks, P, W, amp):
        k = len(clicks)
        cl = [dict(c, t0=c["t0"] + v[i], wlast=c["wlast"] + v[k + i]) for i, c in enumerate(clicks)]
        return cl, P + 0.01 * v[2 * k: 2 * k + 2], W + 0.01 * v[2 * k + 2: 2 * k + 4], np.array([1.0, amp[1] + 0.01 * v[2 * k + 4]])


    r0 = y[NA:NB] - model(init["g"], clicks, P, W, amp)
    log(f"initial model (scaled): rms resid in bursts {np.sqrt((r0[mask]**2).mean()):.5f}  outside {np.sqrt((r0[~mask]**2).mean()):.5f}")
    for it in range(6):
        T, S = all_edges(clicks, P, W, amp)
        g = solve_g(T, S)
        r = y[NA:NB] - render(knots, g, T, S, NA, NB)
        log(f"iter {it}: after g-solve  rms resid in bursts {np.sqrt((r[mask]**2).mean()):.5f}  outside {np.sqrt((r[~mask]**2).mean()):.5f}")

        def fun(v):
            cl, P_, W_, amp_ = unpack(v, clicks, P, W, amp)
            return (y[NA:NB] - model(g, cl, P_, W_, amp_))[mask]
        res = optimize.least_squares(fun, np.zeros(2 * len(clicks) + 5), diff_step=1e-2, x_scale=1.0, max_nfev=12)
        clicks, P, W, amp = unpack(res.x, clicks, P, W, amp)
        log(f"        after timing fit rms {np.sqrt((res.fun**2).mean()):.5f}  P {P}  W {W}  amp {amp}")

    T, S = all_edges(clicks, P, W, amp)
    g = solve_g(T, S)
    r = y[NA:NB] - render(knots, g, T, S, NA, NB)
    log("final rms resid in bursts", np.sqrt((r[mask] ** 2).mean()), "orig rms in bursts", np.sqrt((y[NA:NB][mask] ** 2).mean()))
    for c in clicks:
        log({k: (round(float(v), 3) if k != "n" and k != "cls" else v) for k, v in c.items()})
    # ---- how does the new step response compare with the (scaled) initial one?
    fine = np.abs(knots) <= K
    a = (g[fine] @ init["g"][fine]) / (init["g"][fine] @ init["g"][fine])
    d = g - a * init["g"]
    log(f"new g vs initial g: best scale {a:.4f}; shape difference rms {np.sqrt((d[fine]**2).mean()):.5f} (g rms {np.sqrt((g[fine]**2).mean()):.4f}), max {np.abs(d[fine]).max():.5f}")

    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(5, 1, figsize=(16, 24))
        ax[0].plot(knots, g, lw=0.7, label="new"); ax[0].plot(knots, init["g"], lw=0.7, label="initial (scaled)"); ax[0].legend()
        ax[0].set_xlim(-30, 60); ax[0].set_title("step response g (fast part)"); ax[0].grid()
        ax[1].plot(knots / sr * 1000, g, lw=0.7); ax[1].plot(knots / sr * 1000, init["g"], lw=0.7); ax[1].set_title("step response g (ms)"); ax[1].grid(); ax[1].set_ylim(-0.03, 0.03)
        c = clicks[3]
        s = slice(int(c["t0"]) - 100 - NA, int(c["t0"]) + 1300 - NA)
        ax[2].plot(y[NA:NB][s], lw=0.6, label="input"); ax[2].plot(r[s], lw=0.6, label="residual"); ax[2].plot(r0[s], lw=0.6, label="residual, initial model"); ax[2].legend(); ax[2].set_title("click 3")
        tt = np.arange(NA, NB) / sr
        ax[3].plot(tt, y[NA:NB], lw=0.3, label="input"); ax[3].plot(tt, r, lw=0.3, label="residual"); ax[3].legend(); ax[3].set_ylim(-0.1, 0.1)
        ax[4].specgram(r, NFFT=512, Fs=sr, noverlap=448, cmap="magma", vmin=-150, vmax=-40); ax[4].set_title("residual")
        plt.tight_layout(); plt.savefig(plot, dpi=70)
    new = dict(knots=knots, g=g, P=P, W=W, amp=amp)
    stats = dict(n_clicks=len(clicks), level=float(gain), resid_rms=float(np.sqrt((r[mask] ** 2).mean())),
                 orig_rms=float(np.sqrt((y[NA:NB][mask] ** 2).mean())), shape_diff_rms=float(np.sqrt((d[fine] ** 2).mean())))
    return new, stats


if __name__ == "__main__":
    path, init_path, ta, tb, out_path = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    y, nend, _ = pl.load_mono(path)
    model, _ = calibrate(y[:nend], dict(np.load(init_path)), ta, tb, plot=sys.argv[6] if len(sys.argv) > 6 else None)
    np.savez(out_path, **model)
