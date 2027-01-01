"""One leaderboard line per finished experiment: python -m winter.review.leader NAME score.json >> leaderboard.tsv"""
import json
import statistics as st
import sys

SITES = ["Airfield", "Baker", "Carnation", "FHL", "Karen", "MtErie"]
name, path = sys.argv[1], sys.argv[2]
F = json.load(open(path))["folds"]
ap = [F[s]["ap50"] if s in F else None for s in SITES]
got = [a for a in ap if a is not None]
dep = [F[s]["deployable_half_found_on_val"] for s in SITES if s in F]
alert = [d["empty_alert_share"] for s, d in zip([s for s in SITES if s in F], dep) if d["empty_alert_share"] is not None and F[s]["empty_frames"] >= 100]
print("\t".join([name, f"{st.mean(got):.3f}" if got else "-", f"{min(got):.3f}" if got else "-", str(len(got)),
                 f"{st.mean(d['box_recall'] for d in dep):.3f}", f"{st.mean(alert):.3f}" if alert else "-"] + [f"{a:.3f}" if a is not None else "-" for a in ap]))
