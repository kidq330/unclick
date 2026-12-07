"""Remove the metronome from a rehearsal recording: one command per file.

usage: uv run remove_click.py RECORDING [RECORDING ...] [options]
       (from this folder; `nix develop` first if uv is not installed; tests: uv run pytest)

Writes <name>_no-metronome.flac and .ogg next to the recording (trailing silence
cut) and a report to runs/<name>/report.txt. What used to be decided by hand for
every file is measured on the file:

  source   lossy or lossless, identical or dither-only-different channels, where the audio ends
  model    the stored click model (models/*.npz) that fits the recording's quietest
           clicks best, matched to its click level; a new one is calibrated only when
           none fits and the recording has enough music-free clicks
  intro    which clicks have no music around them (they give the noise profile); a
           class without such clicks borrows the profile stored with the model
  checks   nothing left for the detector, sane fits, regular click grid, and a
           ground-truth test with clicks injected into the result

Exit status: 0 all checks passed, 1 delivered with warnings, 2 not delivered.
A failed check is the point where a person (or an LLM) has to look: the report
names the clicks and the times concerned.
"""
import argparse
import glob
import io
import os
import sys
import time
import numpy as np
import soundfile as sf
from scipy import signal
import pipeline as pl
from clickmodel import K

HERE = os.path.dirname(os.path.abspath(__file__))
SR = pl.SR
LOSSY = ("VORBIS", "OPUS", "MPEG_LAYER_I", "MPEG_LAYER_II", "MPEG_LAYER_III")
CLEAN_DB = 30.0        # a click is music-free when its surroundings are this far below the click itself ...
MUSIC_DB = 15.0        # ... and this far below the surroundings of the typical click
EVAL_MAX = 12          # clicks used to compare models
CAL_MIN = (8, 2)       # consecutive music-free clicks (and accents among them) needed to calibrate a new model
CAL_SLACK = 3.0        # dB a stored model may fit worse than on its own recording before a new one is calibrated
GAIN_OK = (0.8, 1.25)  # per-click LS gain outside this range: the fit locked onto something else
LEVEL_TOL = {True: 0.01, False: 0.03}   # allowed error of the click level, lossless / lossy (a lossy codec takes 1-2 % off the clicks under music)
KIND_BONUS = 2.0       # dB in favour of a model from the same kind of source (lossy / lossless) when two fit about equally
BANDS = [(40, 300), (300, 1000), (1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000)]


class Problem(Exception):
    pass


class Report:
    def __init__(self, path):
        self.f = open(path, "w")
        self.checks = []

    def __call__(self, *parts):
        text = " ".join(str(p) for p in parts)
        print(text, flush=True)
        self.f.write(text + "\n")
        self.f.flush()

    def check(self, status, text):
        self.checks.append(status)
        self(f"  {status:4s}  {text}")

    def worst(self):
        return 2 if "FAIL" in self.checks else 1 if "WARN" in self.checks else 0


def times(samples, limit=12):
    s = ", ".join(f"{t / SR:.2f}" for t in samples[:limit])
    return s + (f", ... ({len(samples)} in all)" if len(samples) > limit else "")


# --------------------------------------------------------------------------
# source
# --------------------------------------------------------------------------
def load_source(path):
    info = sf.info(path)
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    if sr != SR:
        raise Problem(f"sample rate is {sr} Hz; the click models are measured at {SR} Hz")
    lr = float(np.abs(x - x[:, :1]).max())
    if lr > 1e-3:
        raise Problem(f"the channels differ (by up to {lr:.3f}); only mono, dual-mono and dither-only differences are handled")
    nz = np.nonzero(np.abs(x).max(axis=1) > 1e-7)[0]
    if len(nz) == 0:
        raise Problem("the file is silent")
    return x, x.mean(axis=1), int(nz[-1]) + 1, info, lr


def output_length(x):
    """Cut the trailing silence: digital zeros, or dither (peak about 5 LSB) from 0.5 s after the last louder sample."""
    a = np.abs(x).max(axis=1)
    return int(min(np.nonzero(a > 1e-7)[0][-1] + 1, np.nonzero(a > 12 / 32768)[0][-1] + SR // 2))


# --------------------------------------------------------------------------
# analysis: click train, music-free clicks, model
# --------------------------------------------------------------------------
def load_library(only=None):
    if only and os.path.exists(only):
        return {os.path.splitext(os.path.basename(only))[0]: dict(np.load(only))}
    lib = {os.path.splitext(os.path.basename(p))[0]: dict(np.load(p)) for p in sorted(glob.glob(os.path.join(HERE, "models", "*.npz")))}
    if only:
        if only not in lib:
            raise Problem(f"no model '{only}' in models/ (have: {', '.join(lib)})")
        lib = {only: lib[only]}
    if not lib:
        raise Problem("no click models in models/")
    return lib


def core(model):
    return {k: model[k] for k in ("knots", "g", "P", "W", "amp")}


def find_train(fitter):
    """The click train as the detector sees it, whatever the click level: the strongest regular peaks."""
    d0, d1 = fitter.scores()
    score = np.maximum(d0, d1)
    pk, _ = signal.find_peaks(score, distance=int(0.1 * SR))
    h = np.sort(score[pk])[::-1]
    if len(h) < 20:
        return None
    sel = score[pk] > 0.5 * h[19]
    ck = pk[sel]
    d = np.diff(ck)
    beat = float(np.median(d))
    rest = score[pk][~sel]
    return dict(pk=ck, cls=(d1[ck] > d0[ck]).astype(int), level=float(np.median(score[ck])), beat=beat,
                regular=float(np.mean(np.abs(d - beat) < 0.05 * beat)),
                margin=float(score[ck].min() / max(rest.max(), 1e-9)) if len(rest) else np.inf)


def surroundings(y, c, beat):
    """Level (dBFS, above 150 Hz) between each click and its neighbours: the louder of the two sides."""
    hp = signal.sosfiltfilt(signal.butter(4, 150, "hp", fs=SR, output="sos"), y)
    ce = np.concatenate([[0.0], np.cumsum(hp ** 2)])

    def level(a, b):
        a, b = int(max(a, 0)), int(min(b, len(y)))
        return 10 * np.log10((ce[b] - ce[a]) / (b - a) + 1e-14) if b - a > 480 else np.nan

    before = [level(max(t - 0.9 * beat, c[i - 1] + 0.07 * SR if i else 0), t - 0.04 * SR) for i, t in enumerate(c)]
    after = [level(t + 0.07 * SR, min(t + 0.9 * beat, c[i + 1] - 0.04 * SR if i + 1 < len(c) else np.inf)) for i, t in enumerate(c)]
    return np.fmax(before, after)


def burst_rms_db(fitter):
    c = dict(t0=2000.0, n=pl.NMIN[0], wlast=fitter.W[0], cls=0)
    w = fitter.synth([c], 6000)[2000: 2000 + int(pl.NMIN[0] * fitter.P[0])]
    return float(10 * np.log10((w ** 2).mean()))


def evaluate(fitter, ypad, pk, cls):
    """Fit the given clicks, match the model's level to them (median LS gain) and return
    (level factor applied, in-burst residual above 300 Hz in dB re the same stretch of the recording)."""
    gain = float(np.median([fitter.fit(int(p), int(c))["gain"] for p, c in zip(pk, cls)]))
    fitter.rescale(gain)
    cl = [fitter.fit(int(p), int(c)) for p, c in zip(pk, cls)]
    hp = signal.butter(4, 300, "hp", fs=SR, output="sos")
    er = ey = 0.0
    for c in cl:
        a, b = max(int(c["t0"]) - 2150, 0), int(c["t0"]) + 3400
        r = ypad[a:b] - fitter.synth([c], b)[a:b]
        s = slice(max(int(c["t0"]) - 150 - a, 0), int(c["t0"]) + 1400 - a)
        er += (signal.sosfiltfilt(hp, r)[s] ** 2).sum()
        ey += (signal.sosfiltfilt(hp, ypad[a:b])[s] ** 2).sum()
    return gain, float(10 * np.log10(er / ey))


def longest_run(mask):
    best, start = (0, 0), None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        if not m and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def choose_model(y, lossless, args, workdir, say):
    """-> (model dict, noise profile from the library scaled to this recording or None, music-free ranges, facts for the report)"""
    ypad = np.concatenate([y, np.zeros(SR)])
    lib = load_library(args.model)
    cand = {}
    for name, m in lib.items():
        f = pl.Fitter(ypad, core(m))
        tr = find_train(f)
        if tr is None or tr["regular"] < 0.8:
            continue
        f.rescale(tr["level"])
        cand[name] = (f, tr)
    if not cand:
        raise Problem("no regular click train found with any stored model: not this metronome, or no metronome at all")
    f0, tr = next(iter(cand.values()))
    pk, cls, beat = tr["pk"], tr["cls"], tr["beat"]
    c = pk + pl.PAD
    say(f"clicks: {len(pk)} at {60 * SR / beat:.1f} BPM ({cls.sum()} accents), first at {c[0] / SR:.2f} s, last at {c[-1] / SR:.2f} s;"
        f" detector margin over everything else {tr['margin']:.1f}x")

    # ---- which clicks have no music around them? First guess: surroundings far below the click and the music
    q = surroundings(y, c, beat)
    qf = np.nan_to_num(q, nan=np.inf)
    rms = burst_rms_db(f0)
    music = float(np.nanmedian(q))
    thr = rms - CLEAN_DB if music < rms - CLEAN_DB else min(rms - CLEAN_DB, music - MUSIC_DB)
    if args.intro is None:
        clean = qf <= thr
    else:
        ranges = [] if args.intro == "none" else pl.intro_ranges(pl.parse_intro(args.intro))
        clean = pl.clean_clicks(c - 600.0, c + 1500.0, ranges)

    # ---- which stored model fits the quietest of them best?
    idx = np.nonzero(clean)[0]
    quiet = len(idx) >= 4
    ev = np.sort(idx[np.argsort(qf[idx])[:EVAL_MAX]] if quiet else np.argsort(qf)[:8])
    fits, raw = {}, {}
    for name, (f, _) in cand.items():
        level, resid = evaluate(f, ypad, pk[ev], cls[ev])
        raw[name] = resid
        fits[name] = resid + (KIND_BONUS if "lossless" in lib[name] and bool(lib[name]["lossless"]) != lossless else 0.0)
        ref = float(lib[name]["resid_db"]) if "resid_db" in lib[name] else np.nan
        say(f"model {name:10s} leaves {resid:6.1f} dB of the {len(ev)} {'music-free' if quiet else 'quietest'} clicks (on its own recording: {ref:.1f} dB)")
    name = min(fits, key=fits.get)
    fitter, resid = cand[name][0], raw[name]
    ref = float(lib[name]["resid_db"]) if "resid_db" in lib[name] else np.nan

    # ---- the noise profile is measured on what the subtraction leaves of the music-free clicks:
    #      their surroundings have to be quieter than that as well
    if args.intro is None:
        if quiet:
            thr = min(thr, rms + resid)
        clean = qf <= thr
        ranges = [(t / SR - 0.025, t / SR + 0.05) for t in c[clean]]
    runs = []
    for i in np.nonzero(clean)[0]:
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    say(f"click level {rms:.1f} dBFS, typical surroundings {music:.1f} dBFS; music-free clicks ({'given' if args.intro else f'surroundings below {thr:.1f} dBFS'}):"
        f" {clean.sum()} ({(clean & (cls == 1)).sum()} accents)" + ("" if not runs else " at " + ", ".join(f"{c[a] / SR:.1f}-{c[b] / SR:.1f} s" if b > a else f"{c[a] / SR:.1f} s" for a, b in runs)))
    facts = dict(model=name, resid_db=resid, clean=int(clean.sum()), calibrated=False)

    # ---- calibrate a new one?
    a, b = longest_run(clean)
    enough = b - a >= CAL_MIN[0] and cls[a:b].sum() >= CAL_MIN[1]
    poor = quiet and not np.isnan(ref) and resid > ref + CAL_SLACK
    if args.calibrate == "always" or (args.calibrate == "auto" and poor and enough):
        if b - a < 4:
            raise Problem("calibration needs at least 4 consecutive music-free clicks")
        import calibrate2
        ta = max(pk[a] - 0.03 * SR, 0) / SR
        tb = min(c[b - 1] + 0.85 * beat, c[b] - 0.04 * SR if b < len(c) else np.inf, len(y) - 1) / SR
        log = open(os.path.join(workdir, "calibration.txt"), "w")
        new, _ = calibrate2.calibrate(y, core(dict(core(lib[name]), g=fitter.g)), ta, tb, plot=os.path.join(workdir, "calibration.png"),
                                      log=lambda *p: log.write(" ".join(str(v) for v in p) + "\n"))
        log.close()
        fnew = pl.Fitter(ypad, new)
        _, rnew = evaluate(fnew, ypad, pk[ev], cls[ev])
        say(f"calibrated on the {b - a} clicks at {ta:.2f}-{tb:.2f} s: residual {rnew:.1f} dB (stored model {name}: {resid:.1f} dB)")
        if rnew < resid - 1.0 or args.calibrate == "always":
            fitter, resid = fnew, rnew
            facts.update(model=f"calibrated on this recording (started from {name})", resid_db=rnew, calibrated=True)
        else:
            say("  no better than the stored model: keeping the stored one")
    elif poor:
        say(f"  note: {name} leaves {resid - ref:.1f} dB more of these clicks than of its own recording's (sound close to the clicks, or a different recording chain)"
            f" and there are too few consecutive music-free clicks to calibrate a new model: the checks below decide")
    if not quiet:
        # the level from 8 clicks under music is rough: use 40 spread over the recording
        sp = np.unique(np.linspace(0, len(pk) - 1, 40).astype(int))
        gain = float(np.median([fitter.fit(int(pk[i]), int(cls[i]))["gain"] for i in sp]))
        fitter.rescale(gain)
        say(f"level matched on {len(sp)} clicks spread over the recording (correction {gain:.4f})")
    model = dict(knots=fitter.knots, g=fitter.g, P=fitter.P, W=fitter.W, amp=fitter.amp)
    fine = np.abs(model["knots"]) <= K
    scale = float((model["g"][fine] @ lib[name]["g"][fine]) / (lib[name]["g"][fine] @ lib[name]["g"][fine]))
    noise_lib = lib[name]["noise"] * scale ** 2 if "noise" in lib[name] else None
    say(f"using model: {facts['model']}, click level {scale:.3f}x that of its own recording")
    facts.update(level=scale, ranges=ranges)
    return model, noise_lib, ranges, facts


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------
def check_result(y, res, model, ranges, noise_lib, lossless, say):
    t0, tend, cls, gain, snr = (res[k] for k in ("t0", "tend", "cls", "gain", "snr"))
    clean = pl.clean_clicks(t0, tend, ranges)
    own = [c for c in (0, 1) if (clean & (cls == c)).sum() >= (1 if noise_lib is None else pl.NOISE_MIN)]
    src = {c: "measured here" if c in own else "from the model's own recording" if noise_lib is not None else "none" for c in (0, 1)}
    text = f"noise profile under the clicks: normal clicks {src[0]}, accents {src[1]}"
    say.check("PASS" if "none" not in src.values() else "WARN", text + ("" if "none" not in src.values() else " (nothing to measure it on: only the click waveform is subtracted)"))

    fo = pl.Fitter(np.concatenate([res["out"], np.zeros(SR)]), model)
    pk_out, _, sc = fo.detect()
    at = max(sc[max(int(a) - pl.PAD - 100, 0): int(b) - pl.PAD + 100].max() for a, b in zip(t0, tend))
    if len(pk_out):
        say.check("FAIL", f"the detector still finds {len(pk_out)} clicks in the output, at {times(pk_out + pl.PAD)} s")
    else:
        say.check("PASS", f"no click left for the detector in the output (score at the click positions at most {at:.2f}, detection needs 0.5)")

    bad = np.nonzero((gain < GAIN_OK[0]) | (gain > GAIN_OK[1]))[0]
    med = float(np.median(gain))
    say(f"        fit gain: median {med:.4f}, 5-95 % {np.percentile(gain, 5):.3f}-{np.percentile(gain, 95):.3f}, range {gain.min():.3f}-{gain.max():.3f};"
        f" fit snr: median {np.median(snr):.1f} dB, lowest {snr.min():.1f} dB")
    if len(bad):
        say.check("FAIL" if len(bad) > 0.02 * len(gain) else "WARN", f"{len(bad)} clicks fitted with a gain outside {GAIN_OK[0]}-{GAIN_OK[1]} (locked onto something else?), at {times(t0[bad])} s")
    else:
        say.check("PASS", f"every click fitted with a gain inside {GAIN_OK[0]}-{GAIN_OK[1]}")
    k = max(len(gain) // 6, 1)
    sixth = [float(np.median(gain[j * k: (j + 1) * k])) for j in range(6) if len(gain[j * k: (j + 1) * k])]
    if abs(med - 1) > LEVEL_TOL[lossless] or max(sixth) - min(sixth) > 0.02:
        say.check("WARN", f"click level off or drifting: median gain {med:.4f}, per sixth of the recording {np.round(sixth, 3).tolist()}")
    else:
        say.check("PASS", f"click level matches the model over the whole recording (within {LEVEL_TOL[lossless] * 100:.0f} %)")

    d = np.diff(t0)
    beat = np.median(d)
    odd = np.nonzero(np.abs(d / beat - 1) > 0.1)[0]
    acc = np.unique(np.nonzero(cls)[0] % 4)
    if len(odd):
        say.check("WARN", f"click spacing breaks the grid {len(odd)} times (missed click, false detection or the metronome was restarted), after {times(t0[odd])} s")
    elif len(acc) > 1:
        say.check("WARN", f"accents are not on every 4th click (positions mod 4: {acc.tolist()})")
    else:
        say.check("PASS", f"clicks sit on a regular grid ({60 * SR / beat:.2f} BPM, largest deviation {np.abs(d - beat).max() / SR * 1e3:.1f} ms), accent on every 4th")

    e = signal.sosfiltfilt(signal.butter(4, [1000, 10000], "bp", fs=SR, output="sos"), res["out"]) ** 2
    ce = np.concatenate([[0], np.cumsum(e)])
    a, b = np.maximum(t0.astype(int), 1440), np.minimum(tend.astype(int), len(e) - 1440)
    con = 10 * np.log10((ce[b] - ce[a]) / np.maximum(b - a, 1) / ((ce[a - 240] - ce[a - 1440] + ce[b + 1440] - ce[b + 240]) / 2400) + 1e-12)
    w = np.argsort(con)[::-1][:6]
    say("        places to spot-check by ear (largest remaining 1-10 kHz contrast, dB): " + ", ".join(f"{t0[i] / SR:.1f} s ({con[i]:+.0f})" for i in w))


def inject_test(res, model, ranges, lossless, noise_lib, workers, say):
    """Ground truth: add synthetic clicks (same model, new timing and lengths) half a beat away from the
    removed ones, push the mix through the source's kind of codec, run the whole pipeline again and
    compare with the click-free signal that went through the same codec."""
    rng = np.random.default_rng(1)
    ref = res["out"]
    half = int(np.median(np.diff(res["t0"])) / 2)
    t0 = res["t0"][:-1] + half + rng.uniform(-150, 150, len(res["t0"]) - 1)
    cls = res["cls"][:-1]
    n, wl = np.zeros(len(t0), int), np.zeros(len(t0))
    for c in (0, 1):
        idx = np.nonzero(res["cls"] == c)[0]
        pick = rng.permutation(idx)[: (cls == c).sum()]
        n[cls == c], wl[cls == c] = res["n"][pick], res["wlast"][pick]
    truth = [dict(t0=a, n=int(b), wlast=float(w), cls=int(c)) for a, b, w, c in zip(t0, n, wl, cls)]
    mix = ref + pl.synth_clicks(model, truth, len(ref) + SR)[: len(ref)]

    def codec(x):
        if lossless:                             # 16-bit rounding with dither stands in for the codec
            return np.round(x * 32768 + rng.triangular(-1, 0, 1, len(x))) / 32768
        buf = io.BytesIO()
        st = np.repeat(np.clip(x, -1, 1)[:, None], 2, axis=1)
        with sf.SoundFile(buf, "w", SR, 2, format="OGG", subtype="VORBIS") as fh:
            for i in range(0, len(st), 16384):   # libsndfile's vorbis writer crashes on one huge write
                fh.write(st[i: i + 16384])
        buf.seek(0)
        return sf.read(buf, dtype="float64")[0][: len(x), 0]

    mix_c, ref_c = codec(mix), codec(ref)
    shifted = [(a + half / SR - 0.005, b + half / SR + 0.005) for a, b in pl.intro_ranges(ranges)]
    r = pl.process(mix_c, model, intro_end=shifted, noise_lib=noise_lib, workers=workers, verbose=False)

    j = np.array([int(np.argmin(np.abs(r["t0"] - t))) for t in t0])
    hit = np.abs(r["t0"][j] - t0) < 1500
    found = np.unique(j[hit])
    missing, extra = t0[~hit], np.delete(r["t0"], found)
    if len(found) < len(t0) or len(extra):
        say.check("FAIL", f"ground-truth test: {len(t0) - len(found)} injected clicks not found (at {times(missing)} s), {len(extra)} detections that were not injected"
                          f" (at {times(extra)} s: real clicks left in the output?)")
        return
    right = r["n"][j] == n
    dt = (r["t0"][j] - t0)[right]
    tend = t0 + (n - 1) * model["P"][cls] + wl
    music = ~pl.clean_clicks(t0, tend, shifted)
    wmask = np.zeros(len(ref), bool)
    for a, b in zip(t0[music], tend[music]):
        wmask[int(a) - pl.PRE: int(b) + pl.POST] = True
    rows = {"with the clicks": [], "waveform subtracted": [], "final output": []}
    for lo, hi in BANDS:
        sos = signal.butter(4, [lo, hi], "bp", fs=SR, output="sos")
        ref_b = (signal.sosfiltfilt(sos, ref_c)[wmask] ** 2).mean()
        for key, sig in zip(rows, (mix_c, r["stage2"], r["out"])):
            rows[key].append(10 * np.log10((signal.sosfiltfilt(sos, sig - ref_c)[wmask] ** 2).mean() / ref_b))
    say("        error under the injected clicks re the music there, dB, bands " + ", ".join(f"{lo}-{hi}" for lo, hi in BANDS) + " Hz")
    for key, v in rows.items():
        say(f"          {key:20s}" + "".join(f"{u:+8.1f}" for u in v))
    gained = np.array(rows["with the clicks"]) - np.array(rows["final output"])
    text = (f"ground-truth test: all {len(t0)} injected clicks found, pulse count right for {right.sum()}, onset error {np.sqrt((dt ** 2).mean()):.3f} samples rms;"
            f" error under the clicks lowered by {gained.min():.0f}-{gained.max():.0f} dB")
    say.check("PASS" if right.mean() >= 0.98 and gained.min() > 3 else "WARN", text)


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------
def export(x, mid, out, base, say):
    removed = np.zeros(len(mid))
    removed[: len(out)] = mid[: len(out)] - out
    end = output_length(x)
    z = (x - removed[:, None])[:end]
    peak = float(np.abs(z).max())
    q = np.clip(np.round(z * 32768), -32768, 32767).astype(np.int16)     # lossless sources bring their own dither along
    sf.write(base + ".flac", q, SR, format="FLAC", subtype="PCM_16")
    with sf.SoundFile(base + ".ogg", "w", samplerate=SR, channels=x.shape[1], format="OGG", subtype="VORBIS", compression_level=0.3) as f:
        for a in range(0, len(z), 16384):                                # libsndfile's Vorbis writer crashes on one huge write
            f.write(np.clip(z[a: a + 16384], -1, 1))
    say(f"written: {base}.flac and .ogg, {end / SR:.3f} s ({(len(x) - end) / SR:.1f} s of trailing silence cut), peak {peak:.3f}; removed signal peak {np.abs(removed).max():.3f}")
    return peak


def check_encoded(base, model, say):
    for ext in ("flac", "ogg"):
        z, _ = sf.read(f"{base}.{ext}", dtype="float64", always_2d=True)
        pk, _, sc = pl.Fitter(np.concatenate([z.mean(axis=1), np.zeros(SR)]), model).detect()
        if len(pk):
            say.check("WARN", f"the detector finds {len(pk)} clicks in the encoded .{ext}, at {times(pk + pl.PAD)} s")
        else:
            say.check("PASS", f"no click for the detector in the encoded .{ext} (highest score {sc.max():.2f})")


def spectrograms(y, out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(6, 1, figsize=(18, 30))
    dur = len(y) / SR
    for k, a in enumerate((0, int(dur * 0.4), int(dur * 0.85))):
        b = min(a + (6 if k == 0 else 4), int(dur))
        for j, (sig, nm) in enumerate(((y, "original"), (out, "output"))):
            ax[2 * k + j].specgram(sig[a * SR: b * SR], NFFT=1024, Fs=SR, noverlap=896, cmap="magma", vmin=-140, vmax=-40, xextent=(a, b))
            ax[2 * k + j].set_title(f"{nm} {a}-{b} s")
    plt.tight_layout()
    plt.savefig(path, dpi=60)
    plt.close(fig)


# --------------------------------------------------------------------------
def run(path, args):
    stem = os.path.splitext(os.path.basename(path))[0]
    workdir = args.workdir or os.path.join(HERE, "runs", stem)
    os.makedirs(workdir, exist_ok=True)
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.join(args.out_dir or os.path.dirname(os.path.abspath(path)), stem + "_no-metronome")
    say = Report(os.path.join(workdir, "report.txt"))
    start = time.time()
    say(f"== {path}")
    try:
        have = [base + e for e in (".flac", ".ogg") if os.path.exists(base + e)]
        if have and not args.force:
            raise Problem(f"{have[0]} exists already (--force to overwrite, --out-dir to write somewhere else)")
        x, mid, nend, info, lr = load_source(path)
        lossless = info.subtype not in LOSSY
        pl.FTOP = args.ftop or (24001.0 if lossless else 19000.0)
        y = mid[:nend]
        say(f"source: {info.format}/{info.subtype} ({'lossless' if lossless else 'lossy'}), {x.shape[1]} channel(s)"
            + ("" if x.shape[1] == 1 else ", identical" if lr == 0 else f", differing by dither only ({lr * 32768:.0f} LSB): working on their mean")
            + f", audio until {nend / SR:.2f} s of {len(x) / SR:.2f} s, peak {np.abs(y).max():.3f}")
        model, noise_lib, ranges, facts = choose_model(y, lossless, args, workdir, say)
        np.savez(os.path.join(workdir, "model.npz"), **model)
        if args.dry_run:
            say("dry run: stopping before the removal\n")
            return 0

        res = pl.process(y, model, intro_end=ranges, noise_lib=noise_lib, workers=args.workers, verbose=False)
        say(f"removed {len(res['t0'])} clicks ({time.time() - start:.0f} s so far); checks:")
        check_result(y, res, model, ranges, noise_lib, lossless, say)
        if args.inject:
            inject_test(res, model, ranges, lossless, noise_lib, args.workers, say)
        if args.keep:
            np.savez(os.path.join(workdir, "result.npz"), **res)
        spectrograms(y, res["out"], os.path.join(workdir, "check.png"))

        if say.worst() == 2 and not args.deliver_anyway:
            base = os.path.join(workdir, "failed_output")
            say("NOT DELIVERED: a check failed. The output as it is goes to the run folder for inspection.")
        peak = export(x, mid, res["out"], base, say)
        if peak >= 1.0:
            say.check("WARN", f"the output reaches {peak:.3f} and was clipped at full scale (the source is that hot already)")
        check_encoded(base, model, say)

        if args.save_model:
            cl = pl.clean_clicks(res["t0"], res["tend"], ranges)
            if min((cl & (res["cls"] == c)).sum() for c in (0, 1)) < pl.NOISE_MIN:
                say(f"model NOT saved as '{args.save_model}': it needs at least {pl.NOISE_MIN} music-free clicks of each kind for the noise profile")
            else:
                os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
                np.savez(os.path.join(HERE, "models", args.save_model + ".npz"), **model, noise=res["noise"], resid_db=facts["resid_db"],
                         lossless=lossless, source=os.path.basename(path))
                say(f"model saved as models/{args.save_model}.npz")
    except Problem as e:
        say(f"  FAIL  {e}")
        say.checks.append("FAIL")
    status = say.worst()
    say(f"result: {['all checks passed', 'delivered with warnings', 'NOT delivered'][status]} ({time.time() - start:.0f} s); report in {workdir}/report.txt\n")
    return status


def main(argv=None):
    ap = argparse.ArgumentParser(description="Remove the metronome from rehearsal recordings.")
    ap.add_argument("recordings", nargs="+")
    ap.add_argument("--out-dir", help="where the cleaned files go (default: next to the recording)")
    ap.add_argument("--force", action="store_true", help="overwrite existing _no-metronome files")
    ap.add_argument("--model", help="use this model (name in models/ or path to an .npz) instead of choosing one")
    ap.add_argument("--intro", help="music-free stretches instead of the measured ones: END, START:END, a comma-separated list of those, or 'none'")
    ap.add_argument("--calibrate", choices=("auto", "always", "never"), default="auto", help="calibrate a new model on the music-free clicks (default: only when no stored model fits)")
    ap.add_argument("--save-model", metavar="NAME", help="store the model and noise profile used as models/NAME.npz")
    ap.add_argument("--no-inject", dest="inject", action="store_false", help="skip the ground-truth test (halves the run time)")
    ap.add_argument("--deliver-anyway", action="store_true", help="write the output next to the recording even when a check fails")
    ap.add_argument("--ftop", type=float, help="highest frequency (Hz) with music in it (default: 19000 for lossy sources, everything for lossless)")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--workdir", help="folder for the report and intermediate files (default: runs/<name>/ next to this script)")
    ap.add_argument("--dry-run", action="store_true", help="analyse the recording and report the choices, then stop")
    ap.add_argument("--keep", action="store_true", help="keep the full result arrays (result.npz, large) in the run folder")
    args = ap.parse_args(argv)
    if args.workdir and len(args.recordings) > 1:
        ap.error("--workdir takes one recording at a time")
    return max(run(p, args) for p in args.recordings)


if __name__ == "__main__":
    sys.exit(main())
