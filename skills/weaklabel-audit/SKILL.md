---
name: weaklabel-audit
description: Audit LLM-derived labels before using them to evaluate a model. Use when someone has free-text reports (for example radiology reports), a model to evaluate, no human gold labels, and wants trustworthy metrics from as little human review as possible; or asks how good their LLM labels are, which labels a person should review, or how many label errors are left.
---

# Auditing LLM-derived labels

The user has reports, a model that scores those reports' cases, and no human labels. Goal:
metrics they can trust, plus a statement of how far to trust them, for a small amount of
human review.

Use the `weaklabel-audit` MCP tools if they are available. Otherwise run the same steps with
the `weaklabel-audit` command (`weaklabel-audit --help`). Both work on a project directory and
write CSV files that people fill in.

## Before starting

Ask for, and do not guess:

1. The reports file and which columns hold the id and the text.
2. The findings to label, each with one line on what counts as present (for example whether
   "mild" or "borderline" counts). Vague definitions are the main source of disagreement later.
3. Where labelling may run. Report text is sent to whatever endpoint labels it. If the reports
   are not de-identified, or the user is not allowed to send them to an outside provider, use a
   model served inside their network, or have them supply labels made elsewhere (`add_labels`).
   Hosted models also cost money. Get an explicit yes before setting `allow_remote`.
4. The model's scores: a CSV with the report id and one score column per finding.

Never ask for an API key. The tools read it from an environment variable the user names.

## Steps

1. **Label with three models.** `label_reports` three times with three different models (or
   `add_labels` for existing files). Answers must be four-state: present, absent, uncertain,
   unmentioned. A 0/1 prompt cannot be used: the "uncertain" answers are one of the two signals
   that locate errors.
2. **Vote and tier.** `vote_and_tier`. The label is the majority vote; a failed answer counts as
   a vote for "not present". Tell the user the tier sizes.
3. **Review queue.** `review_queue` writes `review_queue.csv` (tiers 1-3: split votes, and
   labels where most models said "uncertain"). Tell the user how many labels and reports it
   holds and that a person fills `human_label` (1 or 0) for every row.
4. **Apply the review.** `apply_review` once the file is filled.
5. **Random audit.** `audit_sample` draws random reports; a person fills `audit_sample.csv`;
   `estimate_residual` turns that into an estimate of the errors left, with an interval.
6. **Evaluate.** `evaluate_model`, then report as described below.

`status` says where a project stands and what comes next.

## Rules that are easy to get wrong

- **The review queue is reviewed in full.** It is not a sample. If rows are left blank, say so
  in the final report: unreviewed queue labels are the most error-prone labels in the data.
- **Overall label quality comes only from the random audit.** Never infer it from the review
  queue. The queue was picked because it is bad (often 20-30% wrong); the rest is usually well
  under 1% wrong.
- **You do not fill `human_label`.** Not for the queue and not for the audit. Those columns
  stand in for a person's judgement; filling them yourself makes every later number meaningless.
- **The audit should be blind.** Leave `blind` on, so the auditor does not see the model labels.
- **Zero errors found is not zero errors.** Always quote the upper limit.
- **Small audits say little.** Remaining errors are rare, so intervals are wide. As a guide from
  the Open-I study this tool comes from (0.3% of unreviewed labels wrong): 100 audited reports
  find nothing about one time in five; 200 give a usable upper limit; 400 or more are needed for
  a tight one. If the interval is too wide, call `audit_sample` again to add reports.
- **Missed findings are the hard part.** They hide among a very large number of negative labels.
  If the user cares most about sensitivity, look at `missed_upper_as_share_of_positives` and
  say plainly when it is large.
- **Do not re-run `vote_and_tier` after people have corrected labels.** It refuses, by design.

## What to report at the end

Give all of these together, never the metrics alone:

- How many labels and reports were reviewed, and how many labels the review changed.
- How many reports were audited, how many errors the audit found, and the estimated number of
  errors left with its interval, split into missed and invented findings.
- The model's metrics against the corrected labels, next to the same metrics against the
  uncorrected vote, so the user sees how much the review moved them.
- The caveats: the metrics are against corrected labels, not ground truth; a person reading a
  report settles what the report says, not what the image shows; sensitivity carries the
  uncertainty of the missed-findings limit.

## What this does and does not establish

Supported by the study behind this tool (one data set: 3,666 chest X-ray reports, five
findings, three labelers): label errors concentrate in the tiers the queue covers (3.9% of
labels held 75% of the errors); correcting them brings metrics computed on those labels closer
to metrics computed on human labels, most clearly for F1 and prevalence; a random audit gives an
unbiased estimate of what is left.

Not established: that the same percentages hold on other data (this is why the audit step
exists); that cleaner labels help when *training* a model (in the study they did not, for
simple classifiers on frozen features). Do not present this workflow as a way to improve
training.
