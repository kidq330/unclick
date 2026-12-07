"""Model of the metronome click.

Each click is a gated unipolar pulse wave (a train of +/- step edges at
arbitrary sub-sample times) passed through a fixed linear system (band-limit +
AC coupling). So a click is fully described by its edge times and the system's
step response g(tau), which is stored on a non-uniform knot grid: 1/UP-sample
spacing around the edge, coarse spacing along the slow AC-coupling tail.
"""
import numpy as np

UP = 8        # knots per sample in the fast part of the step response
K = 96        # half-width (samples) of the fast part
TAIL_END = 72000


def make_knots():
    fine = np.arange(-K * UP, K * UP + 1) / UP
    tail = [float(K)]
    step = 1.0 / UP
    while tail[-1] < TAIL_END:
        step = min(step * 1.08, 192.0)
        tail.append(tail[-1] + step)
    return np.concatenate([fine, np.array(tail[1:])])


def click_edges(t0, n, wlast, P, W):
    """Edge times/signs of a burst: n pulses of period P and high-width W
    starting at t0; the last pulse is cut to width wlast."""
    r = t0 + P * np.arange(n)
    f = r + W
    f[-1] = r[-1] + wlast
    return np.concatenate([r, f]), np.concatenate([np.ones(n), -np.ones(n)])


def render(knots, g, times, signs, n0, n1):
    """Model samples n0..n1-1 for the given edges."""
    n = np.arange(n0, n1, dtype=np.float64)
    out = np.zeros(n1 - n0)
    for e, s in zip(times, signs):
        a = int(np.ceil(e + knots[0])) - n0
        b = int(np.floor(e + knots[-1])) + 1 - n0
        a, b = max(a, 0), min(b, n1 - n0)
        if b > a:
            out[a:b] += s * np.interp(n[a:b] - e, knots, g)
    return out
