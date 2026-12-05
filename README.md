<h1 align="center">weaklabel-audit</h1>

<p align="center">
  <b>Trustworthy model evaluation from LLM-derived labels, for a few hours of human review.</b>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue.svg">
  <img alt="MCP server" src="https://img.shields.io/badge/MCP-server-8A2BE2.svg">
  <img alt="Status: research prototype" src="https://img.shields.io/badge/status-research%20prototype-orange.svg">
</p>

---

You have free-text reports, a model to evaluate, and no human labels. An LLM will label the
reports for almost nothing, but some of its labels are wrong, and you have no way to tell how
far that distorts your metrics.

`weaklabel-audit` turns that into a short, defined procedure. Three LLMs label every report.
Where they disagree or hedge, a person decides. A small random audit then measures how many
errors are left. You end up with corrected labels, model metrics computed against them, and a
confidence interval on the errors that remain.

On 3,666 chest X-ray reports, reviewing **3.9% of the labels removed 75% of the label errors**.
Reviewing the same number at random removed 4%.

## Contents

- [How it works](#how-it-works)
- [Results on Open-I](#results-on-open-i)
- [Install](#install)
- [Quick start](#quick-start)
- [Use it from an agent](#use-it-from-an-agent)
- [Command reference](#command-reference)
- [File formats](#file-formats)
- [The statistics](#the-statistics)
- [Privacy](#privacy)
- [Limitations](#limitations)
- [Development](#development)
- [License](#license)

## How it works

```mermaid
flowchart LR
    A[Reports] --> B[3 LLMs label<br/>four states]
    B --> C[Majority vote<br/>+ tiers]
    C -->|tiers 1-3<br/>disagreement or hedging| D[Person reviews<br/>all of them]
    C -->|tiers 4-6<br/>labelers agree| E[Random audit<br/>of a few hundred reports]
    D --> F[Corrected labels]
    E --> F
    E --> G[Errors left:<br/>estimate + interval]
    F --> H[Model metrics]
    G --> H
```

1. **Label with three LLMs** using a four-state prompt: `present`, `absent`, `uncertain`,
   `unmentioned`. Four states are required. A yes/no prompt cannot say "uncertain", and that
   answer is one of the two signals that locate errors.
2. **Take the majority vote.** A failed answer counts as a vote for "not present".
3. **Tier every label** by disagreement and stated uncertainty.

   | Tier | Situation | What happens |
   |:---:|---|---|
   | 1 | Labelers split on present / not present, at least one says uncertain | Reviewed |
   | 2 | Labelers split, none says uncertain | Reviewed |
   | 3 | No labeler says present, but a majority say uncertain | Reviewed |
   | 4 | All labelers say present | Audited at random |
   | 5 | No labeler says present, a minority say uncertain | Audited at random |
   | 6 | No labeler says present, none uncertain | Audited at random |

4. **A person reviews tiers 1 to 3 in full** and corrects them.
5. **Random audit.** Reports are drawn at random. A person checks their not-yet-reviewed labels
   without seeing the model labels. The tool estimates how many errors remain among the labels
   nobody looked at, split into missed and invented findings.
6. **Evaluate the model** against the corrected labels, and report the metrics together with
   the interval from step 5.

> [!IMPORTANT]
> Two rules matter more than the rest.
> The review queue is reviewed in full; it is not a sample.
> Overall label quality is judged only from the random audit, never from the review queue,
> because the queue was selected for being bad.

## Results on Open-I

The workflow comes from a study of the [Open-I](https://openi.nlm.nih.gov/) chest X-ray
collection: 3,666 reports, five findings (18,330 labels), three low-cost LLM labelers, with the
collection's human MeSH coding as the reference.

**Where the errors are.** The majority vote left 217 wrong labels.

| Tier | Labels | Wrong | Error rate |
|:---:|---:|---:|---:|
| 1 | 238 | 62 | 26% |
| 2 | 370 | 67 | 18% |
| 3 | 107 | 33 | 31% |
| 4 | 1,120 | 20 | 1.8% |
| 5 | 312 | 0 | 0% |
| 6 | 16,183 | 35 | 0.2% |

Tiers 1 to 3 are 715 labels (3.9% of the labels, spread over 16% of the reports) and hold 162
of the 217 errors.

**What targeted review buys**, against reviewing the same number of labels at random:

| | No review | Targeted, 3.9% | Random, 3.9% |
|---|---:|---:|---:|
| Wrong labels | 217 | **55** | 208 |
| Error in F1 | 0.0084 | **0.0037** | 0.0082 |
| Error in prevalence | 0.0041 | **0.0016** | 0.0039 |
| Error in sensitivity | 0.0274 | **0.0177** | 0.0264 |
| Error in AUROC | 0.0100 | **0.0075** | 0.0098 |

"Error in" a metric is the root-mean-square difference between the metric computed on these
labels and the same metric computed on the human reference labels, for the same model scores.

**What the audit costs.** The estimate is unbiased, but the errors left are rare (0.3%), so
small audits give wide intervals.

| Reports audited | Mean 95% interval for errors left (truth: 40 to 54, falling as more are corrected) | Audits that find no error |
|---:|---|---:|
| 100 | 7 to 230 | 22% |
| 200 | 11 to 156 | 4.5% |
| 400 | 15 to 113 | 0.2% |
| 1,000 | 16 to 76 | 0% |

Fixing errors is cheap. Showing that what remains is clean costs more.

## Install

```bash
pip install "weaklabel-audit[mcp] @ git+https://github.com/Juggernaut0825/weaklabel-audit.git"
```

Or from a checkout:

```bash
git clone https://github.com/Juggernaut0825/weaklabel-audit.git
```

```bash
pip install -e "./weaklabel-audit[mcp]"
```

Python 3.10 or newer. The core needs only `numpy` and `scipy`. The `mcp` extra is needed only
for the MCP server.

## Quick start

Create a project from a CSV of reports and say what to label:

```bash
weaklabel-audit init work/demo --reports reports.csv --text-column text \
    --domain "chest X-ray radiology reports" \
    --finding "effusion=pleural effusion (count small or trace as present)" \
    --finding "edema=pulmonary edema or vascular congestion"
```

Label with three models. Run this three times with three names and models:

```bash
weaklabel-audit label work/demo --name model_a --model MODEL_ID --base-url http://localhost:8000/v1
```

If you already have four-state labels from elsewhere, register them instead:

```bash
weaklabel-audit add-labels work/demo --name model_a --file model_a.jsonl
```

Vote, tier, and write the review queue:

```bash
weaklabel-audit vote work/demo
```

```bash
weaklabel-audit queue work/demo
```

A person now fills the `human_label` column of `work/demo/review_queue.csv` with `1` or `0`
for every row. Then:

```bash
weaklabel-audit apply-review work/demo
```

Draw the audit sample:

```bash
weaklabel-audit audit-sample work/demo --reports 300
```

A person fills `human_label` in `work/demo/audit_sample.csv`. Then estimate what is left and
evaluate the model:

```bash
weaklabel-audit estimate work/demo
```

```bash
weaklabel-audit evaluate work/demo --scores scores.csv --threshold 0.5
```

At any point, `weaklabel-audit status work/demo` says where the project stands and what comes
next. If the interval is too wide, run `audit-sample` again; the new reports are pooled with
the earlier ones.

### Example output

`examples/openi/demo.py` runs all six steps on Open-I from cached labels, with the reference
coding standing in for the reviewer. It makes no API calls.

```text
review queue: 715 labels (3.9%) in 595 reports (16.2%)
review applied: 715 reviewed, 162 changed; true errors now 55 = 35 missed + 20 invented

audit: 400 reports, 1937 labels checked, 2 errors found and corrected
  errors_left    estimate 16, 95% interval 0 to 64
  missed_left    estimate 8, 95% interval 0 to 50
  invented_left  estimate 8, 95% interval 0 to 50
  upper limit on the error rate of labels nobody looked at: 0.41%
  upper limit on missed findings as a share of positives: 3.5%
  truth: 53 errors left = 34 missed + 19 invented

  labels used          AUROC   sens    spec    F1      prevalence
  vote only            0.8392  0.7250  0.8084  0.3225  0.0753
  after review+audit   0.8398  0.7121  0.8089  0.3292  0.0782
  gold (reference)     0.8340  0.6969  0.8083  0.3269  0.0791
```

This particular audit happened to find only 2 errors, so its point estimate (16) is low; the
interval still contains the truth (53). That is the reason to report the interval and not the
point estimate.

## Use it from an agent

### MCP server

Add the server to any MCP client:

```json
{
  "mcpServers": {
    "weaklabel-audit": { "command": "weaklabel-audit-mcp" }
  }
}
```

| Tool | Step | Purpose |
|---|:---:|---|
| `init_project` | 0 | Create a project from a reports file and finding definitions |
| `label_reports` | 1 | Label all reports with one LLM |
| `add_labels` | 1 | Register labels produced elsewhere |
| `vote_and_tier` | 2, 3 | Majority vote and tiers |
| `review_queue` | 4 | Write the queue a person reviews in full |
| `apply_review` | 4 | Read the filled queue and correct the labels |
| `audit_sample` | 5 | Draw random reports for the audit |
| `estimate_residual` | 5 | Estimate the errors left, with an interval |
| `evaluate_model` | 6 | Model metrics against the corrected labels |
| `status` | any | Progress and next step |

The tools return counts and file paths. They never return report text, so the text stays out
of the client model's context. People read it in the CSV files.

### Skill

[`skills/weaklabel-audit/SKILL.md`](skills/weaklabel-audit/SKILL.md) tells an agent the order
of the steps, what to ask the user first, the mistakes to avoid, and what the final report has
to contain. Copy the folder into your agent's skills directory. For Claude Code that is
`~/.claude/skills/` or a project's `.claude/skills/`.

The skill uses the MCP tools when they are connected and the command line otherwise.

## Command reference

| Command | Step | What it does |
|---|:---:|---|
| `init` | 0 | Create a project (`--reports`, `--id-column`, `--text-column`, `--finding`, `--findings-file`, `--domain`) |
| `label` | 1 | Label with one LLM (`--name`, `--model`, `--base-url`, `--api-key-env`, `--allow-remote`, `--workers`, `--limit`) |
| `add-labels` | 1 | Register a JSONL of labels (`--name`, `--file`) |
| `vote` | 2, 3 | Majority vote and tiers |
| `queue` | 4 | Write `review_queue.csv` (`--hide-votes`) |
| `apply-review` | 4 | Read the filled queue |
| `audit-sample` | 5 | Draw random reports (`--reports N`, `--seed`, `--show-votes`) |
| `estimate` | 5 | Estimate the errors left |
| `evaluate` | 6 | Model metrics (`--scores`, `--threshold`) |
| `status` | any | Progress and next step |

Every command prints a JSON summary and writes its files into the project directory.

## File formats

**Reports.** A CSV with an id column and one or more text columns.

**Labels from elsewhere.** JSONL, one report per line:

```json
{"report_id": "R001", "labels": {"effusion": "present", "edema": "uncertain"}}
```

**Model scores.** A CSV with `report_id` and one score column per finding. Higher means more
likely present.

**Review queue and audit sample.** CSVs written by the tool. A person fills `human_label` with
`1` or `0` (`yes` / `no` and `present` / `absent` are also accepted) and may use `note`.

**Project directory.**

| File | Content |
|---|---|
| `project.json` | Findings, labelers, domain, seed |
| `reports.csv` | Report id and text |
| `labels/<name>.jsonl` | One labeler's answers |
| `labels.csv` | One row per label: votes, tier, vote label, current label, source |
| `review_queue.csv`, `audit_sample.csv` | Files a person fills in |
| `residual.json`, `evaluation.json` | Results |

## The statistics

`m` reports are audited out of `R`, drawn uniformly at random without replacement, and `k`
errors are found among their unreviewed labels.

- **Estimate.** The `R - m` unaudited reports are estimated to hold `(R - m) / m × k` errors.
- **Interval.** Exact Poisson limits on `k` are scaled by `R / m` to bound the total before the
  audit, and the `k` errors found are subtracted, since those are now corrected.
- **Coverage.** In simulation on the Open-I numbers, the 95% interval contained the truth in
  97% or more of audits, for audits of 100 to 2,000 reports.
- **By kind of error.** Missed and invented findings get separate estimates. Each interval is
  at the stated confidence on its own, not jointly.

The interval assumes errors do not cluster inside reports. On Open-I the 55 remaining errors
sat in 55 different reports. The tool warns when an audited report holds two or more errors.

Missed findings are the hard case. They hide among a very large number of negative labels, so
their upper limit stays loose until the audit is large. If sensitivity is the number you care
about, check `missed_upper_as_share_of_positives` before quoting it.

## Privacy

- `label` sends report text to the endpoint you name. If that endpoint is not on this machine,
  the command refuses unless you pass `--allow-remote`.
- Only send de-identified reports that you are permitted to share with that provider.
  Otherwise use a model served inside your own network; any OpenAI-compatible
  `/chat/completions` endpoint works.
- API keys are read from an environment variable (`--api-key-env`) and are never written to
  disk or printed.
- Project directories contain report text. `.gitignore` excludes `work/`. Keep projects out of
  version control.

## Limitations

- **One data set.** The percentages above come from Open-I and will differ elsewhere. The audit
  step exists so that you measure your own.
- **Simulated reviewers.** In the study the "person" was the reference coding. Real reviewers
  are slower and disagree with each other. That was not measured.
- **Labels describe reports, not images.** A person reading a hedged report settles what the
  label should be, not what the image shows.
- **Not a way to improve training.** In the study, cleaner labels made no measurable difference
  to simple classifiers trained on frozen image features.
- **Three labelers.** The tier rules accept more, but were validated with exactly three.
- **Hosted labelling is lightly tested.** The `label` command is tested against a local mock
  server, not against any real provider.

## Development

```bash
pip install -e ".[mcp,dev]"
```

```bash
pytest
```

To rerun the Open-I example you need a checkout of the study repository, which holds the
reports, the cached labels and the model scores:

```bash
python examples/openi/demo.py --course-repo /path/to/isye6740-label-noise-cxr
```

Issues and pull requests are welcome.

## Acknowledgements

Built on the Open-I chest X-ray collection from the U.S. National Library of Medicine
(Demner-Fushman et al., 2016). The workflow grew out of a course project for Georgia Tech
CSE/ISyE 6740.

## License

[MIT](LICENSE)
