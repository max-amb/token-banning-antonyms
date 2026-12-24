# Saved results

These are byte-for-byte copies of the compressed traces. `SHA256SUMS` verifies
them with `sha256sum -c SHA256SUMS` from this directory. The existing reports and
their result JSON files were not replaced by the v2 run.

| Trace | Result files and report |
|---|---|
| [`v1-pilot.trace.jsonl.gz`](v1-pilot.trace.jsonl.gz) | [Artifacts](../artifacts/) · [Report](../v1.md) |
| [`v1-holdout.trace.jsonl.gz`](v1-holdout.trace.jsonl.gz) | [Artifacts](../holdout-artifacts/) · [Report](../v1-holdout.md) |
| [`v1-long-gpt2.trace.jsonl.gz`](v1-long-gpt2.trace.jsonl.gz) | [Artifacts](../long-artifacts/gpt2/) · [Report](../v1-long.md) |
| [`v1-long-qwen.trace.jsonl.gz`](v1-long-qwen.trace.jsonl.gz) | [Artifacts](../long-artifacts/qwen/) · [Report](../v1-long.md) |
| [`v1-smoke.trace.jsonl.gz`](v1-smoke.trace.jsonl.gz) | [Smoke-test artifacts](v1-smoke/) (no judge) |
| [`v2-sol.trace.jsonl.gz`](v2-sol.trace.jsonl.gz) | [Artifacts](../v2-artifacts/) · [Report](../v2.md) |

For example, to audit the pilot from the archive without relying on `runs/`,
run `python report/audit.py report/artifacts --trace report/archives/v1-pilot.trace.jsonl.gz`
from the repository root.
