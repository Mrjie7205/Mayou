# Mayou Continuous Optimization Loop

## Objective

The loop improves execution correctness, recognition quality, and latency while
preserving ledger, conservation, confidence, and action-state invariants. Match
score and rank are descriptive until at least 100 independent rooms exist.

The desired steady state is maintenance, not endless revision churn: accepted
cohorts continue to run, but a new revision is created only for a reproducible,
material, addressable, and bounded-risk issue.

## Control Plane

`tools/autonomy/campaign_orchestrator.py` owns the authoritative state. Only one
process may mutate a campaign because every operation acquires a renewable lease.
The state, policy snapshot, events, decisions, repair requests, test logs, backups,
and cohort evidence all live under one independent runtime campaign directory.

The code-repair worker is intentionally not authoritative. It may analyze a queued
request and edit only files declared in a repair plan. The orchestrator captures
pre-edit hashes and backups before granting that scope.

## State Flow

```text
observing -> awaiting_evidence -> repair_queued -> repairing -> testing
     ^                                                |          |
     |                                                |          +-> repair_queued (automatic rollback)
     |                                                +------------- rollback_blocked (concurrent edit)
     |
     +-- promoted <- confirmation_ready <- canary_ready
```

Accepted cohorts with no worthwhile candidate eventually enter `maintenance`.
Correctness invariant failures freeze action services immediately. A proposal that
weakens a protected gate or exceeds the automatic blast-radius envelope enters
`human_review` instead of being patched.

## Worth-Changing Decision

The decision is replayable and ordered:

1. A correctness invariant failure is `fix_now`.
2. An incomplete or cross-revision cohort is evidence collection, never a patch.
3. A quality issue needs independent rooms, repeated episodes, replay proof, a
   falsifiable root cause, and enough addressable error mass.
4. Expected improvement must clear the metric-specific minimum detectable value.
5. False-positive cost, blast radius, and implementation uncertainty are deducted
   from expected benefit.
6. Only positive risk-adjusted value opens a bounded experiment.

Every outcome is one of `fix_now`, `open_experiment`, `collect_more`, `reject`, or
`human_review`, with reasons and missing evidence stored beside the candidate.

## Promotion Contract

A repair must provide evidence fixtures, positive tests, negative controls, and a
targeted replay command where applicable. The mandatory ladder then runs the full
suite, perception, recognition, auto-player strategy, claim replay, and discard
replay. Protected control-plane hashes must remain unchanged.

Passing offline tests produces `canary_ready`; it does not promote the revision.
The candidate still needs one fresh three-room canary and one independent
confirmation cohort, both fully accepted under the same source revision. A failed
gate restores only the files captured by the repair plan, and only when their
post-edit hashes prove there was no concurrent modification.

## Starting A Campaign

```powershell
python -m tools.autonomy.campaign_orchestrator init `
  --campaign-dir runtime/autonomous_campaign_<timestamp> `
  --policy config/autonomous-optimization-policy.json `
  --baseline-revision final697 `
  --source-campaign-state runtime/optimization_campaign_5_20260731_003841/campaign-state.json
```

The local orchestrator remains deterministic. A scheduled Codex worker may service
repair requests and live cohort boundaries, but it must always read the campaign
state first and use the CLI transitions rather than editing state JSON directly.
