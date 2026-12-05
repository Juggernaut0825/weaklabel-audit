"""Run the whole workflow on the Open-I chest X-ray reports, with the MeSH gold labels playing
the human reviewer. No API calls: it reads labels that were already produced.

    python examples/openi/demo.py --course-repo /path/to/isye6740-label-noise-cxr --workdir work/openi

Needs a checkout of the study repository, which holds the reports (poc/data/openi_reports.csv),
the cached four-state answers of three LLMs (poc/data/llm_labels_*.jsonl) and out-of-fold model
scores (exp/results_eval/scores.npz). Nothing is copied into this repository.

Because gold is known here, the script can also print what a real site cannot see: the true
number of errors before and after each step.
"""
import argparse
import csv
import os
import shutil
import sys

import numpy as np

from weaklabel_audit import core

FINDINGS = {
    "cardiomegaly": "enlarged heart / cardiomegaly (count borderline or mild enlargement as present)",
    "opacity": "any lung opacity, infiltrate, consolidation, airspace disease or density",
    "atelectasis": "atelectasis (any, including subsegmental or basilar)",
    "effusion": "pleural effusion / pleural fluid (count small or trace as present)",
    "edema": "pulmonary edema or pulmonary vascular congestion",
}
LABELERS = {"haiku": "haiku55", "gemini": "gflashlite", "gpt_nano": "nano41"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--course-repo", required=True)
    ap.add_argument("--workdir", default="work/openi")
    ap.add_argument("--audit-reports", type=int, default=400)
    ap.add_argument("--model", default="A_gold", help="model in scores.npz to evaluate")
    a = ap.parse_args()
    data = os.path.join(a.course_repo, "poc", "data")
    z = np.load(os.path.join(a.course_repo, "exp", "results_eval", "scores.npz"), allow_pickle=True)
    uids, fz = [str(u) for u in z["uids"]], [str(f) for f in z["findings"]]
    gold = {(u, f): int(z["gold"][i, j]) for i, u in enumerate(uids) for j, f in enumerate(fz)}

    if os.path.exists(a.workdir):
        shutil.rmtree(a.workdir)
    os.makedirs(a.workdir)
    keep = set(uids)
    reports = os.path.join(a.workdir, "_reports_in.csv")
    with open(os.path.join(data, "openi_reports.csv"), newline="") as fh, open(reports, "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["uid", "findings", "impression"])
        for r in csv.DictReader(fh):
            if r["uid"] in keep:
                w.writerow([r["uid"], r["findings"], r["impression"]])
    d = a.workdir
    core.init_project(d, reports, FINDINGS, "uid", ("findings", "impression"),
                      domain="chest X-ray radiology reports", seed=20261205)
    for name, tag in LABELERS.items():
        s = core.add_labels(d, name, os.path.join(data, f"llm_labels_{tag}.jsonl"))
        print(f"labeler {name}: {s['reports_without_answer']} reports without an answer, "
              f"{s['failed_labels']} failed labels")

    def wrong():
        rows = core._labels(d)
        miss = sum(int(r["label"]) == 0 and gold[(r["report_id"], r["finding"])] == 1 for r in rows)
        inv = sum(int(r["label"]) == 1 and gold[(r["report_id"], r["finding"])] == 0 for r in rows)
        return miss + inv, miss, inv

    def fill(path):
        rows = core.read_csv(path)
        for r in rows:
            r["human_label"] = gold[(r["report_id"], r["finding"])]
        core.write_csv(path, rows, list(rows[0]))

    s = core.vote(d)
    print(f"\nvote: {s['labels']} labels; true errors (known only because gold exists): "
          "%d = %d missed + %d invented" % wrong())
    for t, v in s["tiers"].items():
        print(f"  tier {t}: {v['labels']:6d}  {v['meaning']}")
    q = core.review_queue(d)
    print(f"\nreview queue: {q['labels']} labels ({q['share_of_labels']:.1%}) in {q['reports']} reports "
          f"({q['share_of_reports']:.1%})")
    fill(q["file"])
    r = core.apply_review(d)
    print(f"review applied: {r['reviewed']} reviewed, {r['changed']} changed; "
          "true errors now %d = %d missed + %d invented" % wrong())

    au = core.audit_sample(d, a.audit_reports)
    fill(au["file"])
    e = core.estimate_residual(d)
    print(f"\naudit: {e['reports_audited']} reports, {e['labels_checked']} labels checked, "
          f"{e['errors_left']['found']} errors found and corrected")
    for k in ("errors_left", "missed_left", "invented_left"):
        v = e[k]
        print(f"  {k:14s} estimate {v['estimate']:.0f}, 95% interval {v['lower']:.0f} to {v['upper']:.0f}")
    print(f"  upper limit on the error rate of labels nobody looked at: {e['error_rate_upper']:.2%}")
    print(f"  upper limit on missed findings as a share of positives: {e['missed_upper_as_share_of_positives']:.1%}")
    print("  truth: %d errors left = %d missed + %d invented" % wrong())

    mi = [str(m) for m in z["models"]].index(a.model)
    scores = os.path.join(d, "_scores.csv")
    with open(scores, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["report_id", *fz])
        for i, u in enumerate(uids):
            w.writerow([u, *z["scores"][mi, 0, i]])          # repeat 0: out-of-fold scores (logits)
    ev = core.evaluate(d, scores, threshold=0.0)
    print(f"\nmodel {a.model}, macro over {len(fz)} findings (threshold: logit 0)")
    print("  labels used          AUROC   sens    spec    F1      prevalence")
    rows = core._labels(d)
    from weaklabel_audit.core import metrics
    gm = {}
    for j, f in enumerate(fz):
        rr = [r for r in rows if r["finding"] == f]
        idx = {u: i for i, u in enumerate(uids)}
        gm[f] = metrics([gold[(r["report_id"], f)] for r in rr],
                        [z["scores"][mi, 0, idx[r["report_id"]], j] for r in rr], 0.0)
    keys = ["auroc", "sensitivity", "specificity", "f1", "prevalence"]
    g = {k: float(np.mean([gm[f][k] for f in fz])) for k in keys}
    for name, m in (("vote only", ev["macro_vote_only"]), ("after review+audit", ev["macro_corrected"]),
                    ("gold (reference)", g)):
        print(f"  {name:20s} " + "  ".join(f"{m[k]:.4f}" for k in keys))
    print(f"\nproject written to {os.path.abspath(d)}")


if __name__ == "__main__":
    sys.exit(main())
