import csv
import json
import random

import pytest

from weaklabel_audit import core

FINDINGS = {"a": "finding a", "b": "finding b"}


def make_project(tmp_path, n=400, seed=1):
    """Synthetic data: a hidden truth, an `ambiguous` flag per label, three noisy labelers that
    err and hedge mostly on ambiguous labels, plus rare errors they all share."""
    rng = random.Random(seed)
    d = str(tmp_path / "proj")
    reports = tmp_path / "reports.csv"
    truth, st = {}, {n_: {} for n_ in ("m1", "m2", "m3")}
    with open(reports, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["report_id", "text"])
        for i in range(n):
            w.writerow([f"R{i}", f"report text {i}"])
    for i in range(n):
        rid = f"R{i}"
        for f in FINDINGS:
            y = int(rng.random() < 0.15)
            amb = rng.random() < 0.08
            shared = rng.random() < 0.01          # all three wrong together, with confidence
            truth[(rid, f)] = y
            for m in st:
                if shared:
                    s = "absent" if y else "present"
                elif amb:
                    s = rng.choice(["present", "uncertain", "absent"])
                else:
                    s = "present" if y else rng.choice(["absent", "unmentioned"])
                st[m].setdefault(rid, {})[f] = s
    core.init_project(d, str(reports), FINDINGS)
    for m in st:
        p = tmp_path / f"{m}.jsonl"
        with open(p, "w") as fh:
            for rid, lab in st[m].items():
                fh.write(json.dumps({"report_id": rid, "labels": lab}) + "\n")
        core.add_labels(d, m, str(p))
    return d, truth


def fill(path, truth):
    rows = core.read_csv(path)
    for r in rows:
        r["human_label"] = truth[(r["report_id"], r["finding"])]
    core.write_csv(path, rows, list(rows[0]))


def n_wrong(d, truth):
    return sum(int(r["label"]) != truth[(r["report_id"], r["finding"])] for r in core._labels(d))


@pytest.mark.parametrize("ones,nu,k,tier", [(3, 0, 3, 4), (0, 0, 3, 6), (0, 1, 3, 5), (0, 2, 3, 3),
                                             (0, 3, 3, 3), (1, 0, 3, 2), (2, 0, 3, 2), (1, 1, 3, 1),
                                             (2, 1, 3, 1), (1, 2, 3, 1), (5, 0, 5, 4), (0, 2, 5, 5),
                                             (0, 3, 5, 3)])
def test_tiers(ones, nu, k, tier):
    assert core.tier_of(ones, nu, k) == tier


def test_vote_needs_three(tmp_path):
    d, _ = make_project(tmp_path)
    cfg = core.load_project(d)
    cfg["labelers"] = cfg["labelers"][:2]
    core.write_json(f"{d}/project.json", cfg)
    with pytest.raises(ValueError):
        core.vote(d)


def test_failed_answer_votes_zero(tmp_path):
    d, _ = make_project(tmp_path, n=5)
    p = tmp_path / "m3.jsonl"
    p.write_text(json.dumps({"report_id": "R0", "labels": {"a": "garbage"}}) + "\n")
    out = core.add_labels(d, "m3", str(p))
    assert out["failed_labels"] == 1 + 1 + 4 * 2          # a unusable, b missing, 4 reports absent
    core.vote(d)
    assert all(r["m3"] == "failed" for r in core._labels(d))


def test_full_workflow(tmp_path):
    d, truth = make_project(tmp_path)
    s = core.vote(d)
    assert sum(t["labels"] for t in s["tiers"].values()) == 800
    before = n_wrong(d, truth)
    q = core.review_queue(d)
    assert 0 < q["labels"] < 200
    assert core.apply_review(d)["complete"] is False          # nothing filled yet
    fill(q["file"], truth)
    r = core.apply_review(d)
    assert r["complete"] and r["reviewed"] == q["labels"]
    after = n_wrong(d, truth)
    assert after < before                                     # the review removed errors
    assert all(int(x["tier"]) > 3 for x in core._labels(d) if int(x["label"]) != truth[(x["report_id"], x["finding"])])

    with pytest.raises(RuntimeError):
        core.vote(d)                                          # would discard the review

    a = core.audit_sample(d, 100)
    with pytest.raises(RuntimeError):
        core.estimate_residual(d)                             # nothing filled
    fill(a["file"], truth)
    e = core.estimate_residual(d)
    assert e["reports_audited"] == 100
    left = n_wrong(d, truth)                                  # audited labels are now corrected
    assert e["errors_left"]["found"] == after - left
    assert e["errors_left"]["lower"] <= left <= e["errors_left"]["upper"]

    a2 = core.audit_sample(d, 50)                             # enlarge the audit
    assert a2["round"] == 2 and a2["reports_drawn_total"] == 150
    rows = core.read_csv(a2["file"])
    assert len({r["report_id"] for r in rows}) <= 150
    assert sum(r["human_label"] != "" for r in rows) == a["labels_to_check"]   # round 1 kept
    fill(a2["file"], truth)
    assert core.estimate_residual(d)["reports_audited"] == 150

    scores = tmp_path / "scores.csv"
    rng = random.Random(0)
    with open(scores, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["report_id", "a", "b"])
        for i in range(400):
            w.writerow([f"R{i}"] + [0.7 * truth[(f"R{i}", f)] + 0.3 * rng.random() for f in FINDINGS])
    ev = core.evaluate(d, str(scores), threshold=0.5)
    assert ev["macro_corrected"]["auroc"] >= ev["macro_vote_only"]["auroc"]
    assert ev["residual"]["reports_audited"] == 150
    assert core.status(d)["audit"]["estimate_available"]


def test_review_queue_keeps_answers_and_rejects_bad_values(tmp_path):
    d, truth = make_project(tmp_path, n=100)
    core.vote(d)
    q = core.review_queue(d)
    fill(q["file"], truth)
    assert core.review_queue(d)["already_filled"] == q["labels"]      # re-export keeps answers
    rows = core.read_csv(q["file"])
    rows[0]["human_label"] = "maybe"
    core.write_csv(q["file"], rows, list(rows[0]))
    with pytest.raises(ValueError):
        core.apply_review(d)


def test_audit_is_blind_and_excludes_queue(tmp_path):
    d, _ = make_project(tmp_path, n=100)
    core.vote(d)
    a = core.audit_sample(d, 30)
    rows = core.read_csv(a["file"])
    assert "vote_label" not in rows[0]
    tier = {(r["report_id"], r["finding"]): int(r["tier"]) for r in core._labels(d)}
    assert all(tier[(r["report_id"], r["finding"])] > 3 for r in rows)
    with pytest.raises(ValueError):
        core.audit_sample(d, 71)                                      # only 70 reports left


@pytest.mark.parametrize("m", [100, 400, 1000])
def test_interval_coverage(m):
    """Simulated audits of a population with rare, unclustered errors: the interval for the
    errors left covers the truth at least as often as stated, also for large audits."""
    rng = random.Random(3)
    R, K, hit, trials = 2000, 30, 0, 2000
    bad = set(rng.sample(range(R), K))
    for _ in range(trials):
        k = len(bad & set(rng.sample(range(R), m)))
        lo, hi = core.residual_interval(k, m, R)
        hit += lo <= K - k <= hi
    assert hit / trials >= 0.95
