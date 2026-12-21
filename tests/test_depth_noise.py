"""The noise analysis, on synthetic recordings with known noise. No webcam needed."""
import sys

import numpy as np
import pytest

from understudy.config import ROOT, load_config
from understudy.depth_noise import NOT_MEASURED, BadRecording, Recording, analyse, render
from understudy.hand import SIZE_METRICS

sys.path.insert(0, str(ROOT / "scripts"))
import measure_depth_noise as tool  # noqa: E402

NOISE = 0.005  # 0.5% size jitter
CONDITIONS = {"Date": "2000-01-01", "Camera image": "1280 x 720",
              "Processing per frame": "20 ms (median)"}


def recording(seconds, amplitude=0.0, noise=NOISE, dropout=0.0, fps=30, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fps)) / fps
    log_size = np.log(200) + amplitude * np.sin(2 * np.pi * t / 5)
    lost = rng.random(len(t)) < dropout
    sizes = {}
    for metric in SIZE_METRICS:
        sizes[metric] = np.exp(log_size + rng.normal(0, noise, len(t)))
        sizes[metric][lost] = np.nan
    return Recording(t, sizes)


@pytest.fixture
def cfg():
    return load_config().depth


def test_recovers_known_noise(cfg):
    report = analyse(recording(10), recording(20, amplitude=0.15), cfg)
    expected = 1000 * cfg.gain * NOISE
    assert report.fps == pytest.approx(30)
    for result in report.metrics.values():
        assert result.still_raw_mm == pytest.approx(expected, rel=0.15)
        assert result.still_filtered_mm < result.still_raw_mm
        assert result.still_drift_mm < expected
        assert result.motion_raw_mm == pytest.approx(expected, rel=0.25)
        assert result.motion_range_mm == pytest.approx(1000 * cfg.gain * 0.3, rel=0.1)
        assert 0 < result.filter_lag_ms < 200


def test_slow_sway_counts_as_wobble_but_not_as_fast_jitter(cfg):
    still = recording(10)
    for metric in SIZE_METRICS:
        still.sizes[metric] = still.sizes[metric] * np.exp(0.01 * np.sin(2 * np.pi * still.t / 4))
    result = analyse(still, recording(20, 0.15), cfg).metrics["wrist_to_middle"]
    noise_mm = 1000 * cfg.gain * NOISE
    assert result.still_raw_mm > 1.5 * noise_mm
    assert result.still_fast_raw_mm == pytest.approx(noise_mm, rel=0.15)
    assert result.still_fast_filtered_mm < result.still_fast_raw_mm


def test_hand_still_settling_at_the_start_is_refused(cfg):
    """What happened in the first real recording: a dip in the first two seconds."""
    still = recording(10)
    for metric in SIZE_METRICS:
        still.sizes[metric] = still.sizes[metric] * np.exp(-0.08 * np.exp(-still.t))
    with pytest.raises(BadRecording, match="settled"):
        analyse(still, recording(20, 0.15), cfg)


def test_noise_free_motion_has_almost_no_residual(cfg):
    report = analyse(recording(10, noise=0), recording(20, amplitude=0.15, noise=0), cfg)
    for result in report.metrics.values():
        assert result.still_raw_mm < 0.01
        assert result.motion_raw_mm < 0.5


def test_occasional_dropouts_are_tolerated_and_reported(cfg):
    report = analyse(recording(10, dropout=0.1), recording(20, 0.15, dropout=0.1), cfg)
    assert 0.8 < report.still_detection < 1.0
    assert all(np.isfinite(list(vars(r).values())).all() for r in report.metrics.values())


@pytest.mark.parametrize("still, motion, message", [
    (recording(10, dropout=0.5), recording(20, 0.15), "still: hand found"),
    (recording(10, amplitude=0.15), recording(20, 0.15), "moved too much"),
    (recording(10), recording(20), "barely moved"),
    (recording(2), recording(20, 0.15), "shorter"),
    (recording(10, fps=5), recording(20, 0.15), "frames per second"),
    (Recording(np.array([]), {m: np.array([]) for m in SIZE_METRICS}), recording(20), "shorter"),
])
def test_bad_recordings_are_refused_and_leave_the_document_alone(
        cfg, tmp_path, still, motion, message):
    doc = tmp_path / "doc.md"
    doc.write_text("original")
    with pytest.raises(BadRecording, match=message):
        tool.write_report(doc, cfg, still, motion, CONDITIONS)
    assert doc.read_text() == "original"


def test_report_replaces_every_placeholder(cfg, tmp_path):
    raw, doc = tmp_path / "raw.npz", tmp_path / "doc.md"
    tool.save_raw(raw, recording(10), recording(20, 0.15), CONDITIONS)
    tool.write_report(doc, cfg, *tool.load_raw(raw))
    text = doc.read_text()
    assert NOT_MEASURED not in text
    assert "Status: **measured**" in text and "2000-01-01" in text


def test_unmeasured_document_invents_no_numbers(cfg):
    results = render(cfg).split("## Results")[1].split("## Method")[0]
    rows = [r for r in results.splitlines() if r.startswith(("| Still", "| Motion"))]
    assert len(rows) == 9
    assert all(r.count(NOT_MEASURED) == len(SIZE_METRICS) for r in rows)


def test_capture_flow_with_fake_camera(cfg, monkeypatch):
    """Runs both phases of the real capture code on fake frames, clock and keyboard."""
    from synthetic_hand import landmarks

    clock = [0.0]

    class Camera:
        released = False

        def read(self):
            clock[0] += 1 / 30
            return True, np.zeros((720, 1280, 3), dtype=np.uint8)

        def release(self):
            Camera.released = True

    class Tracker:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

        def detect(self, _frame, t):
            return landmarks(0.5 + (0.08 * np.sin(2 * np.pi * t / 5) if t > 18 else 0.0))

    monkeypatch.setattr(tool.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(tool, "open_camera", lambda _i: Camera())
    monkeypatch.setattr(tool, "HandTracker", Tracker)
    monkeypatch.setattr(tool.cv2, "imshow", lambda *_a: None)
    monkeypatch.setattr(tool.cv2, "waitKey", lambda _d: ord(" "))
    monkeypatch.setattr(tool.cv2, "destroyAllWindows", lambda: None)

    still, motion, conditions = tool.measure(0)
    assert conditions["Camera image"] == "1280 x 720"
    assert len(still.t) == pytest.approx(300, abs=2) and len(motion.t) == pytest.approx(600, abs=2)
    assert Camera.released
    analyse(still, motion, cfg)
