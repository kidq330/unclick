"""Regression tests on synthetic recordings: pink-ish noise as the music, clicks rendered
from the stored WAV-chain model at known sub-sample times, 16-bit dither as the recording chain.

    uv run pytest                  everything (about 40 s)
    uv run pytest -m "not slow"    the core only (about 10 s)
"""
import re
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

import pipeline as pl
import remove_click

SR = pl.SR
ROOT = Path(__file__).resolve().parent.parent


def make_recording(n_clicks, beat, n_intro, level=1.0, seed=0):
    """-> music, click waveform, true click parameters, model. The first n_intro clicks have no music around them."""
    rng = np.random.default_rng(seed)
    stored = np.load(ROOT / "models" / "wav.npz")
    model = {k: stored[k] for k in ("knots", "g", "P", "W", "amp")}
    model["g"] = model["g"] * level
    first = 0.3
    length = int((first + n_clicks * beat + 0.5) * SR)
    # noise falling by 6 dB per octave above 500 Hz: white noise would be far brighter than any rehearsal
    music = signal.sosfilt(signal.butter(1, [100, 500], "bp", fs=SR, output="sos"), rng.standard_normal(length))
    music *= 0.03 / music.std() * (1 + 0.5 * np.sin(2 * np.pi * 0.7 * np.arange(length) / SR))
    start = int((first + (n_intro - 0.5) * beat) * SR)
    music[:start] = 0.0
    music[start: start + 960] *= np.linspace(0, 1, 960)
    truth = []
    for i in range(n_clicks):
        cls = int(i % 4 == 0)
        W = float(model["W"][cls])
        truth.append(dict(t0=(first + i * beat) * SR + rng.uniform(-100, 100), cls=cls,
                          n=int(rng.integers(20, 32) if cls else rng.integers(10, 17)),
                          wlast=W if rng.random() < 0.5 else float(rng.uniform(1.0, W - 1.0))))
    return music, pl.synth_clicks(model, truth, length), truth, model


def to_16_bit(x, rng):
    return np.round(x * 32768 + rng.triangular(-1, 0, 1, x.shape)) / 32768


def error_under_clicks_db(out, music, truth, model, which):
    """Error of `out` against the click-free music inside the windows of the given clicks, dB re the music there."""
    mask = np.zeros(len(music), bool)
    for c in which:
        end = c["t0"] + (c["n"] - 1) * model["P"][c["cls"]] + c["wlast"]
        mask[int(c["t0"]) - pl.PRE: int(end) + pl.POST] = True
    n = min(len(out), len(music))
    mask = mask[:n]
    return 10 * np.log10(((out[:n] - music[:n])[mask] ** 2).mean() / (music[:n][mask] ** 2).mean())


@pytest.fixture(scope="module")
def take():
    music, clicks, truth, model = make_recording(n_clicks=8, beat=0.45, n_intro=4)
    y = to_16_bit(music + clicks, np.random.default_rng(10))
    intro_end = truth[4]["t0"] / SR - 0.1
    ftop, pl.FTOP = pl.FTOP, 24001.0          # lossless source
    try:
        res = pl.process(y, model, intro_end=intro_end, verbose=False)
    finally:
        pl.FTOP = ftop
    return dict(music=music, y=y, truth=truth, model=model, intro_end=intro_end, res=res)


def test_every_click_is_found_with_its_parameters(take):
    res, truth = take["res"], take["truth"]
    assert len(res["t0"]) == len(truth)
    assert res["cls"].tolist() == [c["cls"] for c in truth]
    assert res["n"].tolist() == [c["n"] for c in truth]
    assert np.abs(res["t0"] - [c["t0"] for c in truth]).max() < 0.05          # samples
    assert np.abs(res["wlast"] - [c["wlast"] for c in truth]).max() < 0.5
    assert np.abs(res["gain"] - 1).max() < 0.03


def test_music_under_the_clicks_is_restored(take):
    before = error_under_clicks_db(take["y"], take["music"], take["truth"], take["model"], take["truth"][4:])
    after = error_under_clicks_db(take["res"]["out"], take["music"], take["truth"], take["model"], take["truth"][4:])
    assert before > 5            # the clicks are well above the music to begin with
    assert after < -30


def test_nothing_changes_away_from_the_clicks(take):
    res, y = take["res"], take["y"]
    far = np.ones(len(y), bool)
    for a, b in zip(res["t0"], res["tend"]):
        far[max(int(a) - 2000, 0): int(b) + 2000] = False
    assert np.abs(res["out"] - res["stage2"])[far].max() < 1e-9               # the noise stage only touches the click frames


def test_detector_finds_nothing_in_the_output(take):
    pk, _, score = pl.Fitter(np.concatenate([take["res"]["out"], np.zeros(SR)]), take["model"]).detect()
    assert len(pk) == 0
    assert score.max() < 0.3


def test_parallel_fitting_gives_the_same_result(take):
    ftop, pl.FTOP = pl.FTOP, 24001.0
    try:
        res = pl.process(take["y"], take["model"], intro_end=take["intro_end"], verbose=False, workers=2)
    finally:
        pl.FTOP = ftop
    assert np.array_equal(res["out"], take["res"]["out"])


def test_intro_forms():
    assert pl.parse_intro("9.0") == 9.0
    assert pl.parse_intro("2.9:5.5") == (2.9, 5.5)
    assert pl.parse_intro("2.9:5.5,60:61.2") == [(2.9, 5.5), (60.0, 61.2)]
    t0 = np.array([1.0, 3.0, 5.0, 60.5]) * SR
    for intro, want in ((4.0, [1, 1, 0, 0]), ((2.0, 6.0), [0, 1, 1, 0]), ([(0.0, 2.0), (60.0, 61.2)], [1, 0, 0, 1]), ([], [0, 0, 0, 0])):
        assert pl.clean_clicks(t0, t0 + 1000, intro).tolist() == [bool(w) for w in want]


def test_recording_without_a_metronome_is_refused(tmp_path):
    music, _, _, _ = make_recording(n_clicks=12, beat=0.5, n_intro=0, seed=2)
    sf.write(tmp_path / "plain.wav", to_16_bit(np.stack([music, music], axis=1), np.random.default_rng(3)), SR, subtype="PCM_16")
    assert remove_click.main([str(tmp_path / "plain.wav"), "--workdir", str(tmp_path / "run")]) == 2
    assert "no regular click train" in (tmp_path / "run" / "report.txt").read_text()
    assert not (tmp_path / "plain_no-metronome.flac").exists()


def test_existing_output_is_not_overwritten(tmp_path):
    (tmp_path / "take.wav").write_bytes(b"")
    (tmp_path / "take_no-metronome.flac").write_bytes(b"keep me")
    assert remove_click.main([str(tmp_path / "take.wav"), "--workdir", str(tmp_path / "run")]) == 2
    assert (tmp_path / "take_no-metronome.flac").read_bytes() == b"keep me"


@pytest.mark.slow
def test_whole_command_on_a_quieter_click(tmp_path):
    """Stereo 16-bit WAV with a click at 0.6x the stored level: the command has to pick the WAV model,
    find the level and the music-free clicks itself, pass its own checks and deliver both files."""
    music, clicks, truth, model = make_recording(n_clicks=24, beat=0.42, n_intro=8, level=0.6, seed=1)
    x = to_16_bit(np.stack([music + clicks] * 2, axis=1), np.random.default_rng(11))       # dither differs per channel
    sf.write(tmp_path / "take.wav", x, SR, subtype="PCM_16")
    status = remove_click.main([str(tmp_path / "take.wav"), "--out-dir", str(tmp_path / "out"), "--workdir", str(tmp_path / "run"), "--workers", "4"])
    report = (tmp_path / "run" / "report.txt").read_text()
    assert status == 0, report
    assert "using model: wav" in report
    assert abs(float(re.search(r"click level ([\d.]+)x", report).group(1)) - 0.6) < 0.01
    assert "ground-truth test: all 23 injected clicks found, pulse count right for 23" in report
    for ext in ("flac", "ogg"):
        z, sr = sf.read(tmp_path / "out" / f"take_no-metronome.{ext}", always_2d=True)
        assert sr == SR and z.shape[1] == 2
    z, _ = sf.read(tmp_path / "out" / "take_no-metronome.flac", always_2d=True)
    assert error_under_clicks_db(z.mean(axis=1), music, truth, model, truth[8:]) < -30
