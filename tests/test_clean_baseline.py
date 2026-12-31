import pytest

pytest.importorskip("cv2")
from winter.clean import baseline as A
from winter.clean import build as B


def row(n, boxes, flight="f"):
    return {"path": f"{flight}/{n}", "flight": flight, "frame": n, "w": 640, "h": 512, "boxes": boxes, "status": "person" if boxes else "empty"}


def box(x, y=100, s=20):
    return [x, y, x + s, y + s]


def test_two_people_keep_their_tracks_when_the_camera_moves():
    q = [row(n, [box(100 + 30 * n), box(300 + 30 * n, 300)]) for n in range(8)]
    ids = {}
    for p, j, t in B.link_tracks(q, {n: (30 / 640, 0) for n in range(8)}):
        ids.setdefault(j, set()).add(t)
    assert ids == {0: {0}, 1: {1}}


def test_long_absence_starts_a_new_track():
    q = [row(n, [box(100)] if n < 5 or n > 40 else []) for n in range(46)]
    assert len({t for *_, t in B.link_tracks(q, {})}) == 2


def test_choose_caps_a_dominant_track_and_balances_empties():
    q = [row(n, [box(1)]) for n in range(1000)] + [row(n, [box(1)], "g") for n in range(10)] + [row(n, [], "e") for n in range(5000)]
    tr = {r["path"]: [r["flight"]] for r in q if r["boxes"]}
    person, empty = A.choose(q, tr, {"g/3"})
    assert len(person) == A.PER_TRACK + 9 == len(empty) and "g/3" not in person


def scored():
    q = [row(n, [box(100)]) for n in range(10)] + [row(n, [], "e") for n in range(100)]
    pr = {r["path"]: [] for r in q}
    for n in range(4, 8):
        pr[f"f/{n}"] = [[*box(102), .9], [*box(400), .2]]
    pr["e/1"], pr["e/2"] = [[*box(5), .8]], [[*box(5), .3]]
    return A.table(q, pr, {f"f/{n}": ["210327_Airfield_FLIR_IR_1#0"] for n in range(10)})


def test_scoring_counts_people_and_false_alerts():
    t = scored()
    r = A.at(t, .5)
    assert (r["found_once"], r["found_3plus_frames"], r["tracks"], r["empty_frames_alerting"]) == (1, 1, 1, 1)
    assert r["box_recall"] == .4 and r["precision"] == .8 and r["median_seconds_to_first"] == .8
    assert abs(A.average_precision(t) - .4) < 1e-9


def test_threshold_respects_alert_budget():
    t = scored()
    assert A.at(t, A.threshold(t, .01))["empty_frames_alerting"] == 1
    assert A.at(t, A.threshold(t, 0))["empty_frames_alerting"] == 0


def test_one_person_cannot_be_matched_twice():
    assert A.match([box(100), box(101)], [box(100)]) == [0, -1]


def test_frame_rate_is_per_flight_and_unknown_stays_unknown():
    assert A.fps("210924_FHL_Enterprise_IR_0406") == 2.91 and A.fps("210924_FHL_Enterprise_IR_0567") == 2.73
    assert A.fps("210417_MtErie_Enterprise_IR_0004") is None
