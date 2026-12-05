# weaklabel-audit

You have free-text reports, a model to evaluate, and no human labels. An LLM can label the
reports for almost nothing, but some of its labels are wrong, and you cannot tell how wrong
your evaluation numbers are as a result.

`weaklabel-audit` is a workflow for that situation. It gets you corrected labels, model metrics
computed against them, and an estimate (with a confidence interval) of how many labels are
still wrong, for a small amount of human review.

It ships in three forms that share one core:

- a command line tool, `weaklabel-audit`;
- an MCP server, `weaklabel-audit-mcp`, exposing each step as a tool;
- an agent skill, `skills/weaklabel-audit/SKILL.md`, that tells an agent in which order to use
  the tools and which mistakes to avoid.

Status: research prototype. It has been run end to end on one data set (see
[Evidence and limits](#evidence-and-limits)).

## The workflow

1. **Label with three LLMs**, using a four-state prompt: present, absent, uncertain,
   unmentioned. Four states are required; a 0/1 prompt cannot say "uncertain", and that answer
   is one of the two signals used below.
2. **Majority vote.** A failed answer counts as a vote for "not present".
3. **Tier every label** by disagreement and stated uncertainty:

   | tier | situation | what happens |
   |---|---|---|
   | 1 | labelers split on present / not present, at least one says uncertain | reviewed |
   | 2 | labelers split, none says uncertain | reviewed |
   | 3 | no labeler says present, but a majority say uncertain | reviewed |
   | 4 | all labelers say present | audited at random |
   | 5 | no labeler says present, a minority say uncertain | audited at random |
   | 6 | no labeler says present, none uncertain | audited at random |

4. **A person reviews tiers 1-3 in full** and corrects them. This is not a sample.
5. **Random audit.** Reports are drawn at random; a person checks their not-yet-reviewed
   labels without seeing the model labels. From the errors found, the tool estimates how many
   errors remain among the labels nobody looked at, split into missed and invented findings.
6. **Evaluate the model** against the corrected labels, and report the metrics together with
   the upper limit from step 5.

Two rules matter more than the rest. Overall label quality is judged only from the random
audit, never from the review queue, because the queue was picked for being bad. And an audit
that finds no errors has not shown there are none: read the upper limit.

## Install

```bash
pip install -e ".[mcp]"
```

Python 3.10 or newer. The core needs only numpy and scipy; `mcp` is needed only for the server.

## Command line

```bash
weaklabel-audit init work/demo --reports reports.csv --text-column text \
    --domain "chest X-ray radiology reports" \
    --finding "effusion=pleural effusion (count small or trace as present)" \
    --finding "edema=pulmonary edema or vascular congestion"
```

Then, one labeler at a time (three in total), either call a model:

```bash
weaklabel-audit label work/demo --name model_a --model MODEL_ID --base-url http://localhost:8000/v1
```

or register labels you produced elsewhere:

```bash
weaklabel-audit add-labels work/demo --name model_a --file model_a.jsonl
```

and continue:

```bash
weaklabel-audit vote work/demo
```
```bash
weaklabel-audit queue work/demo
```
```bash
weaklabel-audit apply-review work/demo
```
```bash
weaklabel-audit audit-sample work/demo --reports 300
```
```bash
weaklabel-audit estimate work/demo
```
```bash
weaklabel-audit evaluate work/demo --scores scores.csv --threshold 0.5
```

Between `queue` and `apply-review`, and between `audit-sample` and `estimate`, a person fills
the `human_label` column (1 or 0) of `review_queue.csv` / `audit_sample.csv`.
`weaklabel-audit status work/demo` says where a project stands and what comes next.
`audit-sample` can be run again to enlarge the audit when the interval is too wide.

### Files

| file | format |
|---|---|
| reports | CSV with an id column and one or more text columns |
| labels from elsewhere | JSONL, one report per line: `{"report_id": "...", "labels": {"effusion": "present", "edema": "uncertain"}}` |
| model scores | CSV with `report_id` and one score column per finding (higher = more likely present) |

### Labelling and privacy

`label` talks to any OpenAI-compatible `/chat/completions` endpoint and reads the API key from
an environment variable (`--api-key-env`, default `OPENAI_API_KEY`). It sends report text to
that endpoint. If the endpoint is not on this machine, the command refuses unless you pass
`--allow-remote`. Only do that for de-identified reports that you are permitted to send to that
provider; otherwise use a model served inside your own network. Hosted models cost money.

Project directories contain report text. `.gitignore` excludes `work/`; keep projects out of
version control.

## MCP server

```json
{
  "mcpServers": {
    "weaklabel-audit": { "command": "weaklabel-audit-mcp" }
  }
}
```

Tools: `init_project`, `label_reports`, `add_labels`, `vote_and_tier`, `review_queue`,
`apply_review`, `audit_sample`, `estimate_residual`, `evaluate_model`, `status`.

The tools return counts and file paths. They never return report text, so the text stays out of
the client model's context; people read it in the CSV files.

## Skill

Copy `skills/weaklabel-audit/` into your agent's skills directory (for Claude Code:
`~/.claude/skills/` or a project's `.claude/skills/`). The skill works with the MCP tools when
they are connected and with the command line otherwise.

## How the estimate works

`m` reports are audited out of `R`, and `k` errors are found among their unreviewed labels.
Reports are drawn uniformly at random without replacement, so the `R - m` unaudited reports are
estimated to hold `(R - m) / m * k` errors. The interval takes exact Poisson limits on `k`,
scales them by `R / m` to bound the total before the audit, and subtracts the `k` errors found,
since those are now corrected. In simulation on the Open-I numbers below it covers the truth in
97% or more of audits, for audits of 100 to 2,000 reports.

The interval assumes errors do not cluster inside reports. The tool warns when an audited
report holds two or more errors.

## Evidence and limits

The workflow comes from a study of 3,666 Open-I chest X-ray reports, five findings (18,330
labels), three LLM labelers, with the data set's human MeSH coding as the reference.

- Majority vote left 217 wrong labels. Tiers 1-3 held 715 labels (3.9% of labels, in 16% of the
  reports) and 162 of those errors (75%). After reviewing them, 55 errors remained.
- Reviewing the same number of labels at random removed about 9 errors.
- Metrics computed on the corrected labels were closer to metrics computed on the human labels,
  most clearly for F1 and prevalence, less for AUROC.
- A random audit estimated the remaining errors without bias, but needed a few hundred reports
  for a useful upper limit, and more for a tight limit on missed findings.

`examples/openi/demo.py` reruns all of this from cached labels, with no API calls:

```bash
python examples/openi/demo.py --course-repo /path/to/isye6740-label-noise-cxr
```

What has not been shown:

- **One data set.** The percentages above will differ elsewhere. The audit step exists so that
  you measure your own.
- **Simulated reviewers.** In the study the "person" was the reference coding. Real reviewers
  are slower and disagree with each other; this was not measured.
- **Labels describe reports, not images.** A person reading a hedged report settles what the
  label should be, not what the image shows.
- **Not a way to improve training.** In the study, cleaner labels made no measurable difference
  to simple classifiers trained on frozen image features.
- **The hosted-model labelling path is tested against a local mock server only**, not against
  any real provider.
- Tier rules were validated with exactly three labelers.

## Development

```bash
pip install -e ".[mcp,dev]"
```
```bash
pytest
```

No licence has been chosen yet; until one is added, the code is not licensed for reuse.
