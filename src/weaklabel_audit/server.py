"""MCP server: the audit workflow as tools.

    weaklabel-audit-mcp            # stdio transport

Tools return counts and file paths. They never return report text, so the text stays out of
the MCP client's context; people read it in the CSV files the tools write.
"""
from __future__ import annotations

from typing import Any

from . import core, labelers

try:                                        # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:                         # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

INSTRUCTIONS = """Audit LLM-derived labels before using them to evaluate a model.
Order: init_project -> label_reports or add_labels (three labelers, four-state answers) ->
vote_and_tier -> review_queue -> (a person fills the file) -> apply_review -> audit_sample ->
(a person fills the file) -> estimate_residual -> evaluate_model. Call status at any time.
Rules: the review queue is reviewed in full, never sampled. Overall label quality is judged
only from the random audit, never from the review queue. Report metrics together with the
upper limit on the errors left. Never fill human_label yourself: that column is for a person."""

mcp = _Server("weaklabel-audit", instructions=INSTRUCTIONS)


@mcp.tool()
def init_project(project_dir: str, reports_csv: str, findings: dict[str, str],
                 id_column: str = "report_id", text_columns: list[str] | None = None,
                 domain: str = "clinical reports", seed: int = 0) -> dict[str, Any]:
    """Create an audit project. `findings` maps each finding name to a one-line definition of
    what counts as present. `reports_csv` needs an id column and one or more text columns."""
    return core.init_project(project_dir, reports_csv, findings, id_column,
                             tuple(text_columns or ["text"]), domain, seed)


@mcp.tool()
def label_reports(project_dir: str, name: str, model: str, base_url: str,
                  api_key_env: str = "OPENAI_API_KEY", allow_remote: bool = False,
                  workers: int = 4, limit: int | None = None) -> dict[str, Any]:
    """Step 1. Label all reports with one LLM through an OpenAI-compatible endpoint, using a
    four-state prompt (present / absent / uncertain / unmentioned). Run it for three different
    models. If `base_url` is not local, report text leaves this machine and this costs money:
    set allow_remote=true only after the user has confirmed both. The API key is read from the
    environment variable named by `api_key_env`; never ask for the key itself."""
    return labelers.label_reports(project_dir, name, model, base_url, api_key_env, allow_remote,
                                  workers, limit)


@mcp.tool()
def add_labels(project_dir: str, name: str, labels_jsonl: str) -> dict[str, Any]:
    """Step 1, alternative. Register four-state labels produced elsewhere: one JSON object per
    line, {"report_id": ..., "labels": {finding: state}}."""
    return core.add_labels(project_dir, name, labels_jsonl)


@mcp.tool()
def vote_and_tier(project_dir: str) -> dict[str, Any]:
    """Steps 2-3. Majority vote over the labelers (needs at least three) and sort every label
    into six tiers by disagreement and stated uncertainty. Tiers 1-3 go to the review queue."""
    return core.vote(project_dir)


@mcp.tool()
def review_queue(project_dir: str, include_votes: bool = True) -> dict[str, Any]:
    """Step 4. Write review_queue.csv with every label in tiers 1-3. A person must fill
    `human_label` for every row: this queue is reviewed in full, it is not a sample."""
    return core.review_queue(project_dir, include_votes)


@mcp.tool()
def apply_review(project_dir: str, file: str | None = None) -> dict[str, Any]:
    """Step 4. Read the filled review queue and correct the labels."""
    return core.apply_review(project_dir, file)


@mcp.tool()
def audit_sample(project_dir: str, n_reports: int, seed: int | None = None,
                 blind: bool = True) -> dict[str, Any]:
    """Step 5. Draw `n_reports` more reports uniformly at random and write their not-yet-reviewed
    labels to audit_sample.csv for a person to check. Can be called again to enlarge the audit.
    Expect wide intervals below about 200 reports."""
    return core.audit_sample(project_dir, n_reports, seed, blind)


@mcp.tool()
def estimate_residual(project_dir: str, file: str | None = None) -> dict[str, Any]:
    """Step 5. From the filled audit sample, estimate how many wrong labels remain among the
    labels nobody looked at, with a confidence interval, split into missed and invented findings."""
    return core.estimate_residual(project_dir, file)


@mcp.tool()
def evaluate_model(project_dir: str, scores_csv: str, threshold: float = 0.5) -> dict[str, Any]:
    """Step 6. Compute AUROC, sensitivity, specificity, PPV, F1 and prevalence for a model against
    the corrected labels (and against the uncorrected vote, for comparison). `scores_csv` has a
    report_id column and one score column per finding. Report these together with `residual`."""
    return core.evaluate(project_dir, scores_csv, threshold)


@mcp.tool()
def status(project_dir: str) -> dict[str, Any]:
    """Where the project stands (tier sizes, review and audit progress) and the next step."""
    return core.status(project_dir)


def main():
    mcp.run()


if __name__ == "__main__":
    main()
