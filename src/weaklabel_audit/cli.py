"""Command line for the audit workflow. Every command prints a JSON summary."""
from __future__ import annotations

import argparse
import json
import sys

from . import core, labelers


def _findings(a):
    if a.findings_file:
        with open(a.findings_file, encoding="utf-8") as fh:
            return json.load(fh)
    out = {}
    for item in a.finding or []:
        k, _, v = item.partition("=")
        out[k.strip()] = v.strip() or k.strip()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="weaklabel-audit", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cmd(name, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("project", help="project directory")
        return p

    p = cmd("init", "create a project from a CSV of reports")
    p.add_argument("--reports", required=True)
    p.add_argument("--id-column", default="report_id")
    p.add_argument("--text-column", action="append", help="repeatable; default: text")
    p.add_argument("--finding", action="append", help="name=definition; repeatable")
    p.add_argument("--findings-file", help="JSON {name: definition}")
    p.add_argument("--domain", default="clinical reports")
    p.add_argument("--seed", type=int, default=0)

    p = cmd("label", "step 1: label the reports with one LLM (OpenAI-compatible endpoint)")
    p.add_argument("--name", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--allow-remote", action="store_true",
                   help="required when the endpoint is not local: report text leaves this machine")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)

    p = cmd("add-labels", "step 1 (alternative): register labels produced elsewhere (JSONL)")
    p.add_argument("--name", required=True)
    p.add_argument("--file", required=True)

    cmd("vote", "steps 2-3: majority vote and tiers")
    p = cmd("queue", "step 4: write review_queue.csv")
    p.add_argument("--hide-votes", action="store_true")
    p = cmd("apply-review", "step 4: read the filled review queue")
    p.add_argument("--file")
    p = cmd("audit-sample", "step 5: draw random reports to audit")
    p.add_argument("--reports", type=int, required=True, dest="n")
    p.add_argument("--seed", type=int)
    p.add_argument("--show-votes", action="store_true")
    p = cmd("estimate", "step 5: estimate the errors left from the filled audit sample")
    p.add_argument("--file")
    p = cmd("evaluate", "step 6: model metrics against the corrected labels")
    p.add_argument("--scores", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    cmd("status", "where the project stands and what to do next")

    a = ap.parse_args(argv)
    d = a.project
    try:
        if a.cmd == "init":
            out = core.init_project(d, a.reports, _findings(a), a.id_column,
                                    tuple(a.text_column or ["text"]), a.domain, a.seed)
        elif a.cmd == "label":
            out = labelers.label_reports(d, a.name, a.model, a.base_url, a.api_key_env,
                                         a.allow_remote, a.workers, a.limit)
        elif a.cmd == "add-labels":
            out = core.add_labels(d, a.name, a.file)
        elif a.cmd == "vote":
            out = core.vote(d)
        elif a.cmd == "queue":
            out = core.review_queue(d, include_votes=not a.hide_votes)
        elif a.cmd == "apply-review":
            out = core.apply_review(d, a.file)
        elif a.cmd == "audit-sample":
            out = core.audit_sample(d, a.n, a.seed, blind=not a.show_votes)
        elif a.cmd == "estimate":
            out = core.estimate_residual(d, a.file)
        elif a.cmd == "evaluate":
            out = core.evaluate(d, a.scores, a.threshold)
        else:
            out = core.status(d)
    except (ValueError, RuntimeError, FileNotFoundError, PermissionError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
