"""The audit workflow: vote, tier, targeted review, random audit, evaluation.

Every function takes a project directory and reads or writes plain CSV / JSON files in it, so
each step can be run from the command line, from the MCP server, or by hand. Summaries returned
to the caller contain counts and file paths only, never report text.

Project directory layout
    project.json        findings (name -> definition), labelers, domain, seed
    reports.csv         report_id, text
    labels/<name>.jsonl one labeler: {"report_id": ..., "labels": {finding: state}}
    labels.csv          one row per (report, finding): votes, tier, vote_label, label, source
    review_queue.csv    labels to review in full (a person fills `human_label`)
    audit_sample.csv    labels of randomly drawn reports (a person fills `human_label`)
    audit.json          which reports were drawn for the audit
    residual.json       estimate of the errors left
    evaluation.json     model metrics against the corrected labels
"""
from __future__ import annotations

import csv
import json
import os
import random
from collections import defaultdict

import numpy as np
from scipy import stats
from scipy.stats import rankdata

STATES = ("present", "absent", "uncertain", "unmentioned")
FAILED = "failed"
TIERS = {
    1: "labelers split on present / not present, and at least one says uncertain",
    2: "labelers split on present / not present, none says uncertain",
    3: "no labeler says present, but a majority say uncertain",
    4: "all labelers say present",
    5: "no labeler says present, a minority say uncertain",
    6: "no labeler says present, none says uncertain",
}
REVIEW_TIERS = (1, 2, 3)

csv.field_size_limit(10 ** 9)


# ---------------------------------------------------------------------------- files
def _p(d, *parts):
    return os.path.join(d, *parts)


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, fields):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def load_project(d):
    cfg = read_json(_p(d, "project.json"))
    if cfg is None:
        raise FileNotFoundError(f"{d} is not an audit project (no project.json); run init first")
    return cfg


def _texts(d):
    return {r["report_id"]: r["text"] for r in read_csv(_p(d, "reports.csv"))}


def _labels(d):
    path = _p(d, "labels.csv")
    if not os.path.exists(path):
        raise FileNotFoundError("labels.csv not found; run the vote step first")
    return read_csv(path)


def _label_fields(cfg):
    return ["report_id", "finding", *cfg["labelers"], "n_present", "n_uncertain", "tier",
            "vote_label", "label", "source"]


def parse_human(v):
    """A reviewer's answer -> 1, 0, or None when left blank."""
    s = str(v if v is not None else "").strip().lower()
    if s == "":
        return None
    if s in ("1", "y", "yes", "present", "true", "pos", "positive"):
        return 1
    if s in ("0", "n", "no", "absent", "false", "neg", "negative"):
        return 0
    raise ValueError(f"cannot read human_label {v!r}; use 1 / 0 (or yes / no, present / absent)")


# ---------------------------------------------------------------------------- step 0
def init_project(d, reports_path, findings, id_column="report_id", text_columns=("text",),
                 domain="clinical reports", seed=0):
    """Create a project from a CSV of reports and a dict {finding: definition}."""
    if not findings:
        raise ValueError("at least one finding is required")
    rows = read_csv(reports_path)
    if not rows:
        raise ValueError("the reports file has no rows")
    missing = [c for c in (id_column, *text_columns) if c not in rows[0]]
    if missing:
        raise ValueError(f"columns {missing} not in {reports_path}; found {list(rows[0])}")
    out, seen = [], set()
    for r in rows:
        rid = r[id_column].strip()
        if not rid or rid in seen:
            raise ValueError(f"empty or duplicate report id {rid!r}")
        seen.add(rid)
        text = "\n".join(f"{c.upper()}: {r[c]}" if len(text_columns) > 1 else r[c] for c in text_columns)
        out.append({"report_id": rid, "text": text})
    os.makedirs(_p(d, "labels"), exist_ok=True)
    write_csv(_p(d, "reports.csv"), out, ["report_id", "text"])
    write_json(_p(d, "project.json"), dict(version=1, domain=domain, findings=dict(findings),
                                           labelers=[], seed=int(seed)))
    return dict(project=os.path.abspath(d), reports=len(out), findings=list(findings))


def normalise_state(v):
    if isinstance(v, dict):
        v = v.get("status")
    s = str(v if v is not None else "").strip().lower()
    return s if s in STATES else FAILED


def add_labels(d, name, path, id_field=None):
    """Register one labeler's four-state output (JSONL). Accepts `report_id` or `uid` as the id
    and either "state" or {"status": "state", ...} per finding. Unusable answers become `failed`."""
    cfg = load_project(d)
    if not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("labeler name must be letters, digits, - or _")
    ids = set(_texts(d))
    got = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            j = json.loads(line)
            rid = j.get(id_field) if id_field else j.get("report_id", j.get("uid"))
            if rid in ids and j.get("labels"):
                got[rid] = {f: normalise_state(j["labels"].get(f)) for f in cfg["findings"]}
    os.makedirs(_p(d, "labels"), exist_ok=True)
    dst = _p(d, "labels", f"{name}.jsonl")
    if os.path.abspath(path) != os.path.abspath(dst):
        with open(dst, "w", encoding="utf-8") as fh:
            for rid in sorted(got):
                fh.write(json.dumps({"report_id": rid, "labels": got[rid]}) + "\n")
    if name not in cfg["labelers"]:
        cfg["labelers"].append(name)
        write_json(_p(d, "project.json"), cfg)
    n_failed = sum(s == FAILED for g in got.values() for s in g.values())
    n_failed += (len(ids) - len(got)) * len(cfg["findings"])
    states = {s: sum(v == s for g in got.values() for v in g.values()) for s in STATES}
    return dict(labeler=name, reports_with_answer=len(got), reports_without_answer=len(ids) - len(got),
                failed_labels=n_failed, states=states, labelers=cfg["labelers"])


def _labeler_states(d, cfg, name):
    got = {}
    with open(_p(d, "labels", f"{name}.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                j = json.loads(line)
                if j.get("labels"):
                    got[j["report_id"]] = j["labels"]
    return got


# ---------------------------------------------------------------------------- steps 2-3
def tier_of(n_present, n_uncertain, k):
    if n_present == k:
        return 4
    if n_present == 0:
        if 2 * n_uncertain > k:
            return 3
        return 5 if n_uncertain else 6
    return 1 if n_uncertain else 2


def vote(d):
    """Majority vote over the labelers and tier every label. A failed answer is a vote for 0."""
    cfg = load_project(d)
    k = len(cfg["labelers"])
    if k < 3:
        raise ValueError(f"need at least 3 labelers for a majority vote, have {k}: {cfg['labelers']}")
    if os.path.exists(_p(d, "labels.csv")) and any(r["source"] != "vote" for r in _labels(d)):
        raise RuntimeError("labels.csv already holds human corrections; voting again would discard them. "
                           "Start a new project directory to change the labelers.")
    st = {n: _labeler_states(d, cfg, n) for n in cfg["labelers"]}
    rows = []
    for rid in _texts(d):
        for f in cfg["findings"]:
            s = {n: normalise_state(st[n].get(rid, {}).get(f)) for n in cfg["labelers"]}
            ones = sum(v == "present" for v in s.values())
            nu = sum(v == "uncertain" for v in s.values())
            y = int(2 * ones > k)
            rows.append({"report_id": rid, "finding": f, **s, "n_present": ones, "n_uncertain": nu,
                         "tier": tier_of(ones, nu, k), "vote_label": y, "label": y, "source": "vote"})
    write_csv(_p(d, "labels.csv"), rows, _label_fields(cfg))
    return status(d)


# ---------------------------------------------------------------------------- step 4
def review_queue(d, include_votes=True):
    """Write review_queue.csv: every label in tiers 1-3, to be reviewed in full."""
    cfg, rows, text = load_project(d), _labels(d), _texts(d)
    path = _p(d, "review_queue.csv")
    old = {}
    if os.path.exists(path):
        old = {(r["report_id"], r["finding"]): r for r in read_csv(path)}
    best = defaultdict(lambda: 9)
    for r in rows:
        if int(r["tier"]) in REVIEW_TIERS:
            best[r["report_id"]] = min(best[r["report_id"]], int(r["tier"]))
    order = {f: i for i, f in enumerate(cfg["findings"])}
    q = [r for r in rows if int(r["tier"]) in REVIEW_TIERS]
    q.sort(key=lambda r: (best[r["report_id"]], r["report_id"], order[r["finding"]]))
    out = []
    for r in q:
        o = old.get((r["report_id"], r["finding"]), {})
        out.append({"report_id": r["report_id"], "finding": r["finding"],
                    "definition": cfg["findings"][r["finding"]], "tier": r["tier"],
                    "why": TIERS[int(r["tier"])], **{n: r[n] for n in cfg["labelers"]},
                    "vote_label": r["vote_label"], "human_label": o.get("human_label", ""),
                    "note": o.get("note", ""), "report_text": text[r["report_id"]]})
    fields = ["report_id", "finding", "definition", "tier", "why"]
    if include_votes:
        fields += [*cfg["labelers"], "vote_label"]
    fields += ["human_label", "note", "report_text"]
    write_csv(path, out, fields)
    return dict(file=os.path.abspath(path), labels=len(out), reports=len({r["report_id"] for r in out}),
                share_of_labels=len(out) / max(len(rows), 1),
                share_of_reports=len({r["report_id"] for r in out}) / max(len(text), 1),
                already_filled=sum(parse_human(r["human_label"]) is not None for r in out),
                instruction="A person fills human_label (1 = present, 0 = not present) for EVERY row, "
                            "then run apply-review. This queue is reviewed in full, not sampled.")


def apply_review(d, path=None):
    """Read the filled review queue and correct labels.csv."""
    cfg, rows = load_project(d), _labels(d)
    idx = {(r["report_id"], r["finding"]): r for r in rows}
    n = changed = blank = outside = 0
    for q in read_csv(path or _p(d, "review_queue.csv")):
        h = parse_human(q.get("human_label"))
        r = idx.get((q["report_id"], q["finding"]))
        if r is None or int(r["tier"]) not in REVIEW_TIERS:
            outside += h is not None
            continue
        if h is None:
            blank += 1
            continue
        n += 1
        changed += h != int(r["vote_label"])
        r["label"], r["source"] = h, "review"
    write_csv(_p(d, "labels.csv"), rows, _label_fields(cfg))
    out = dict(reviewed=n, changed=changed, still_blank=blank, ignored_rows_outside_queue=outside,
               complete=blank == 0)
    if blank:
        out["warning"] = (f"{blank} queue labels have no human_label yet. The residual estimate of the "
                          "audit step does not cover them; finish the queue before reporting results.")
    return out


# ---------------------------------------------------------------------------- step 5
def audit_sample(d, n_reports, seed=None, blind=True):
    """Draw `n_reports` more reports uniformly at random (without replacement, across calls) and
    append their not-yet-reviewed labels (tiers 4-6) to audit_sample.csv."""
    cfg, rows, text = load_project(d), _labels(d), _texts(d)
    state = read_json(_p(d, "audit.json"), dict(reports=[], rounds=[]))
    pool = sorted(set(text) - set(state["reports"]))
    if n_reports < 1 or n_reports > len(pool):
        raise ValueError(f"n_reports must be between 1 and {len(pool)} (reports not yet drawn)")
    rnd = len(state["rounds"]) + 1
    s = int(cfg.get("seed", 0)) * 1000 + rnd if seed is None else int(seed)
    drawn = random.Random(s).sample(pool, n_reports)
    path = _p(d, "audit_sample.csv")
    old = read_csv(path) if os.path.exists(path) else []
    order = {f: i for i, f in enumerate(cfg["findings"])}
    by = defaultdict(list)
    for r in rows:
        if int(r["tier"]) not in REVIEW_TIERS:
            by[r["report_id"]].append(r)
    new = []
    for rid in drawn:
        for r in sorted(by[rid], key=lambda r: order[r["finding"]]):
            new.append({"round": rnd, "report_id": rid, "finding": r["finding"],
                        "definition": cfg["findings"][r["finding"]], "vote_label": r["vote_label"],
                        "human_label": "", "note": "", "report_text": text[rid]})
    fields = ["round", "report_id", "finding", "definition"] + ([] if blind else ["vote_label"]) + \
             ["human_label", "note", "report_text"]
    if old and "vote_label" in old[0] and blind:
        fields.insert(4, "vote_label")
    write_csv(path, old + new, fields)
    state["reports"] += drawn
    state["rounds"].append(dict(round=rnd, n_reports=n_reports, seed=s, blind=bool(blind)))
    write_json(_p(d, "audit.json"), state)
    return dict(file=os.path.abspath(path), round=rnd, reports_drawn=n_reports,
                reports_drawn_total=len(state["reports"]), labels_to_check=len(new),
                reports_with_nothing_to_check=sum(not by[rid] for rid in drawn),
                instruction="A person reads each drawn report and fills human_label (1 / 0) for every "
                            "row, without looking at the model labels. Then run estimate.")


def garwood(k, alpha=0.05):
    """Exact Poisson interval for a count."""
    lo = stats.chi2.ppf(alpha / 2, 2 * k) / 2 if k > 0 else 0.0
    return float(lo), float(stats.chi2.ppf(1 - alpha / 2, 2 * (k + 1)) / 2)


def residual_interval(k, m, R, alpha=0.05):
    """Interval for the errors in the R - m unaudited reports, given k found in m audited ones.

    The total before the audit is bounded by R/m times the Poisson limits on k; the k errors
    found are then subtracted, because they have been corrected. (Scaling the limits by
    (R - m)/m instead is too narrow once a large share of the reports is audited.)
    """
    lo, hi = garwood(k, alpha)
    return max(R / m * lo - k, 0.0), max(R / m * hi - k, 0.0)


def estimate_residual(d, path=None, alpha=0.05):
    """From the filled audit sample, estimate how many wrong labels are left among the labels
    nobody has looked at, and correct the audited ones.

    m audited reports out of R, k errors found in them: the R - m unaudited reports are
    estimated to hold (R - m) / m * k errors (Horvitz-Thompson); see residual_interval.
    """
    cfg, rows, text = load_project(d), _labels(d), _texts(d)
    state = read_json(_p(d, "audit.json"))
    if not state or not state["reports"]:
        raise RuntimeError("no audit sample has been drawn; run audit-sample first")
    idx = {(r["report_id"], r["finding"]): r for r in rows}
    filled, blank = defaultdict(list), defaultdict(int)
    for a in read_csv(path or _p(d, "audit_sample.csv")):
        h = parse_human(a.get("human_label"))
        if h is None:
            blank[a["report_id"]] += 1
        else:
            filled[a["report_id"]].append((a["finding"], h))
    done = [rid for rid in state["reports"] if not blank.get(rid)]
    m, R = len(done), len(text)
    if m == 0:
        raise RuntimeError("no audited report is complete yet (every drawn report still has blank rows)")
    done_set = set(done)
    missed = invented = checked = 0
    per_report = defaultdict(int)
    for rid in state["reports"]:
        for f, h in filled.get(rid, []):
            r = idx[(rid, f)]
            if int(r["tier"]) in REVIEW_TIERS:
                continue
            wrong = h != int(r["vote_label"])
            if rid in done_set:
                checked += 1
                missed += wrong and h == 1
                invented += wrong and h == 0
                per_report[rid] += wrong
            r["label"], r["source"] = h, "audit"
    write_csv(_p(d, "labels.csv"), rows, _label_fields(cfg))
    left = [r for r in rows if int(r["tier"]) not in REVIEW_TIERS and r["report_id"] not in done_set]
    scale = (R - m) / m
    n_pos = sum(int(r["label"]) for r in rows)

    def est(k):
        lo, hi = residual_interval(k, m, R, alpha)
        return dict(found=int(k), estimate=scale * k, lower=lo, upper=hi)

    out = dict(reports=R, reports_audited=m, reports_drawn_but_incomplete=len(state["reports"]) - m,
               labels_checked=checked, labels_not_looked_at=len(left), confidence=1 - alpha,
               errors_left=est(missed + invented), missed_left=est(missed), invented_left=est(invented),
               positives_now=n_pos, notes=[])
    e = out["errors_left"]
    out["error_rate_upper"] = e["upper"] / len(left) if left else 0.0
    out["error_rate_estimate"] = e["estimate"] / len(left) if left else 0.0
    out["missed_upper_as_share_of_positives"] = out["missed_left"]["upper"] / n_pos if n_pos else None
    if missed + invented == 0:
        out["notes"].append("The audit found no errors. That does not show there are none: read the "
                            "upper limit, not the estimate of 0.")
    if any(v >= 2 for v in per_report.values()):
        out["notes"].append("Some audited reports hold two or more errors. The interval assumes errors "
                            "do not cluster inside reports, so it may be too narrow here.")
    q_blank = sum(int(r["tier"]) in REVIEW_TIERS and r["source"] == "vote" for r in rows)
    if q_blank:
        out["notes"].append(f"{q_blank} labels in the review queue were never reviewed. They are not "
                            "covered by this estimate and are likely to contain many errors.")
    out["notes"].append("The three intervals are each at the stated confidence, not jointly.")
    write_json(_p(d, "residual.json"), out)
    return out


# ---------------------------------------------------------------------------- step 6
def metrics(y, s, threshold):
    y, s = np.asarray(y, int), np.asarray(s, float)
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    pred = s >= threshold
    tp, fp = int((pred & pos).sum()), int((pred & ~pos).sum())
    div = lambda a, b: float(a / b) if b else None
    auc = float((rankdata(s)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None
    return dict(n=len(y), positives=n1, prevalence=div(n1, len(y)), auroc=auc,
                sensitivity=div(tp, n1), specificity=div(n0 - fp, n0), ppv=div(tp, tp + fp),
                f1=div(2 * tp, 2 * tp + fp + (n1 - tp)), flagged=div(tp + fp, len(y)))


def evaluate(d, scores_path, threshold=0.5):
    """Score a model against the corrected labels. `scores_path` is a CSV with a report_id column
    and one column of scores per finding (higher = more likely present)."""
    cfg, rows = load_project(d), _labels(d)
    sc = {r["report_id"]: r for r in read_csv(scores_path)}
    out = dict(threshold=threshold, findings={}, reports_scored=0)
    keys = ["auroc", "sensitivity", "specificity", "ppv", "f1", "prevalence"]
    for f in cfg["findings"]:
        if not sc or f not in next(iter(sc.values())):
            continue
        rr = [r for r in rows if r["finding"] == f and r["report_id"] in sc and sc[r["report_id"]][f] != ""]
        s = [float(sc[r["report_id"]][f]) for r in rr]
        out["reports_scored"] = max(out["reports_scored"], len(rr))
        out["findings"][f] = dict(
            corrected=metrics([int(r["label"]) for r in rr], s, threshold),
            vote_only=metrics([int(r["vote_label"]) for r in rr], s, threshold),
            labels_changed_by_people=sum(r["label"] != r["vote_label"] for r in rr))
    if not out["findings"]:
        raise ValueError(f"no finding column of {list(cfg['findings'])} found in {scores_path}")
    for which in ("corrected", "vote_only"):
        out[f"macro_{which}"] = {}
        for k in keys:
            v = [m[which][k] for m in out["findings"].values() if m[which][k] is not None]
            out[f"macro_{which}"][k] = float(np.mean(v)) if v else None
    res = read_json(_p(d, "residual.json"))
    out["residual"] = res and {k: res[k] for k in ("reports_audited", "errors_left", "missed_left",
                                                   "invented_left", "error_rate_upper",
                                                   "missed_upper_as_share_of_positives", "notes")}
    out["caveats"] = [
        "These metrics are computed against corrected labels, not against ground truth; labels that "
        "nobody looked at may still be wrong (see `residual`).",
        "Missed positives that remain make sensitivity look better or worse than it is; check "
        "`missed_upper_as_share_of_positives` before quoting sensitivity.",
    ]
    if res is None:
        out["caveats"].insert(0, "NO AUDIT HAS BEEN RUN: there is no estimate of how many labels are "
                                 "still wrong, so these numbers come with no stated reliability.")
    write_json(_p(d, "evaluation.json"), out)
    return out


# ---------------------------------------------------------------------------- status
def status(d):
    cfg = load_project(d)
    out = dict(project=os.path.abspath(d), findings=list(cfg["findings"]), labelers=cfg["labelers"],
               reports=len(_texts(d)))
    if not os.path.exists(_p(d, "labels.csv")):
        out["next"] = "add at least 3 labelers, then run vote"
        return out
    rows = _labels(d)
    out["labels"] = len(rows)
    out["positives_now"] = sum(int(r["label"]) for r in rows)
    out["tiers"] = {t: dict(labels=sum(int(r["tier"]) == t for r in rows), meaning=TIERS[t],
                            reviewed_in_full=t in REVIEW_TIERS) for t in TIERS}
    q = [r for r in rows if int(r["tier"]) in REVIEW_TIERS]
    out["review_queue"] = dict(labels=len(q), reports=len({r["report_id"] for r in q}),
                               reviewed=sum(r["source"] == "review" for r in q),
                               changed=sum(r["source"] == "review" and r["label"] != r["vote_label"] for r in q))
    a = read_json(_p(d, "audit.json"))
    out["audit"] = dict(reports_drawn=len(a["reports"]) if a else 0,
                        estimate_available=os.path.exists(_p(d, "residual.json")))
    if out["review_queue"]["reviewed"] < len(q):
        out["next"] = "export the review queue, have it reviewed in full, then apply-review"
    elif not a:
        out["next"] = "draw an audit sample (audit-sample), have it checked, then estimate"
    elif not out["audit"]["estimate_available"]:
        out["next"] = "fill audit_sample.csv, then run estimate"
    else:
        out["next"] = "evaluate a model, or draw more audit reports if the interval is too wide"
    return out
