import numpy as np
import pytest

pytest.importorskip("cv2")
from winter.clean import build as B


def test_sensor_comes_from_folder_not_camera_name():
    assert B.parse_folder("210327_Airfield_FLIR_VIS_1")["sensor"] == "VIS"
    assert B.parse_folder("200426_SkookumCreek_Mavic_Mini_VIS_0006")["camera"] == "Mavic_Mini"
    assert B.parse_folder("200717_Mission_FLIR_VIS")["clip"] == ""


def test_pairing_rule():
    assert B.pair_folder("210924_FHL_Enterprise_VIS_0126") == "210924_FHL_Enterprise_IR_0127"
    assert B.pair_folder("220109_Baker_Enterprise_VIS_1") == "220109_Baker_Enterprise_IR_1"
    assert B.pair_folder("210327_Airfield_FLIR_VIS_1") is None


def test_frame_number_ignores_recording_time():
    assert B.frame_number("DJI_0582 (1-10-2022 2-51-42 PM).mp4_00017.jpg") == 17


def test_missing_label_is_not_empty(tmp_path):
    assert B.read_labels(tmp_path / "x.txt", 640, 512)[0] == "unlabelled"
    (tmp_path / "e.txt").write_text("")
    assert B.read_labels(tmp_path / "e.txt", 640, 512)[0] == "empty"
    (tmp_path / "d.txt").write_text("0 .5 .5 .1 .1\n0 .5 .5 .1 .1\n")
    st, b, bad = B.read_labels(tmp_path / "d.txt", 640, 512)
    assert (st, len(b), bad) == ("person", 1, ["duplicate_box"])


@pytest.mark.parametrize("lag", [-1, 0, 3])
def test_lag_is_recovered(lag):
    y = np.random.default_rng(1).normal(size=500)
    n = np.arange(500)
    assert B.best_lag((n, y), (n + lag, y))[0] == lag


def _rows(present, step):
    return [{"frame": i, "path": str(i), "flight": "f", "w": 640, "h": 512, "status": "person" if p else "empty",
             "boxes": [[100 + step * i, 100, 120 + step * i, 120]] if p else []} for i, p in enumerate(present)]


def test_track_gap_follows_camera_motion():
    p = [1, 1, 0, 0, 1, 1]
    move = {i: (30 / 640, 0.0) for i in range(6)}
    assert len(B.track_gaps(_rows(p, 30), move)) == 1
    assert B.track_gaps(_rows([1] * 6, 30), move) == []
    assert B.track_gaps(_rows([1, 1, 0, 0, 0, 0], 30), move) == []


def _boxes(seed=0):
    r = np.random.default_rng(seed)
    return r, r.uniform(.2, .8, (300, 2))


def test_fit_recovers_mapping_among_wrong_matches():
    r, a = _boxes()
    b = a * [1.5, 1.08] + [-.28, -.05]
    m, _ = B.fit(np.vstack([a, r.uniform(0, 1, (150, 2))]), np.vstack([b, r.uniform(0, 1, (150, 2))]))
    assert abs(m[0, 0] - 1.5) < .02 and abs(m[1, 1] - 1.08) < .02 and abs(m[0, 2] + .28 * 640) < 3


def test_fit_refuses_flip_and_collapse():
    _, a = _boxes()
    assert B.fit(a, a * [-1, 1] + [1, 0])[0] is None
    assert B.fit(a, a * .1 + .4)[0] is None


def test_segment_lags_follow_drift():
    y = np.random.default_rng(2).normal(size=900)
    n = np.arange(900)
    late = n + (n >= 450)
    s = B.segment_lags((n, y), (late, y), 0)
    assert s[0][1] == 0 and s[-1][1] == 1


def test_known_false_empties_become_unlabelled():
    f = "210924_FHL_Enterprise_IR_0404"
    got = [B.trust({"flight": f, "frame": n, "status": s})["status"] for n, s in ((215, "empty"), (216, "empty"), (216, "person"))]
    assert got == ["empty", "unlabelled", "person"]
