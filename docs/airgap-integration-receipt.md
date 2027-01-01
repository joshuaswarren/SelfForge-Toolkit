# Air-gapped integration receipt

One JSON file that records one run of SelfForge, NeuralSplice, Remnic, Darkhorse
and Coreglass with no network. For each project it says whether the project
worked offline, and how many outbound calls were counted.

- Schema: [`specs/airgap_integration_receipt.schema.json`](../specs/airgap_integration_receipt.schema.json)
  (JSON Schema 2020-12), for files whose `schema` is `selfforge-combined-airgap-receipt/1`
- Example, from a real run: [`data/receipts/five_component_airgap.json`](../data/receipts/five_component_airgap.json)
- Judge: `python3 tools/airgap_verdict.py RECEIPT.json`

[airgap-audit.md](airgap-audit.md) describes the run itself and its limits.

## Each project

`components` always has all five projects. One that did not run says `NOT RUN`;
it is never left out. Each has two independent pieces of evidence, `smoke` and
`receipt`:

| Field | What it says |
|---|---|
| `repository`, `branch`, `commit` | The code that was tested |
| `smoke.verdict` | **Offline pass or fail** in the shared run: `PASS`, `FAIL`, `SKIP` or `NOT RUN` |
| `smoke.outbound_cloud_calls` | Calls counted while that project's step ran |
| `smoke.commit` | The commit the shared run tested |
| `receipt` | The project's own egress audit, which reaches code the shared run does not. `null` if it wrote none |

Each audit keeps its own field names, so a value can be compared with the
original:

| Project | `receipt.schema` | Calls counted | Passed when |
|---|---|---|---|
| SelfForge | `selfforge-airgap-receipt/1` | `outbound_cloud_calls` | `verdict` is `PASS` |
| NeuralSplice | none | `outbound_attempts` | `exit` is `0`, and every step is `PASS` |
| Remnic | `remnic.airgap-egress-receipt` | `outboundCalls` | `result` is `pass` |
| Darkhorse | `darkhorse-airgap-receipt/1` | `outbound_cloud_calls` | `verdict` is `PASS` |
| Coreglass | `coreglass/airgap-audit-receipt/v1` | `external_calls` | `verdict` is `pass` |

Every `receipt` also has the `commit` it audited. NeuralSplice's and Coreglass's
audits do not write one, so add the commit that was checked out.

Copy only the fields in the schema. It refuses any other, because this repository
is public and Darkhorse is not.

## The whole run

| Field | What it says |
|---|---|
| `repository`, `run_id`, `ci_run_url`, `recorded_at` | Which CI run this is, and when it started |
| `runner` | The runner's labels (optional) |
| `network.interfaces` | The interfaces the run could see. Only `lo` means there was no way out |
| `network.counter_self_check` | `passed`: the counter first caught calls planted for it, so its zero means something |
| `verdict` | `PASS` or `FAIL` |
| `components_total`, `components_passed`, `components_skipped` | Projects in all, projects whose smoke and audit both passed, and projects whose smoke is `SKIP` or `NOT RUN` |
| `outbound_call_count` | Calls in every smoke and every audit |

`network` describes the shared run, and is `null` if that run was not isolated or
its counter was not proven. Each project's own audit isolates and counts for
itself.

## Rules

- **`null` is not zero.** A count is `null` when the calls could not be counted,
  and one `null` makes `outbound_call_count` `null`.
- **`PASS` needs all of the evidence.** The schema refuses a `PASS` unless all
  five smokes and all five audits passed with a count of 0, `lo` was the only
  interface, and the counter was proven.
- **A failed run is a valid receipt.** It says `FAIL` and keeps what was counted.

## What the schema cannot check

`tools/airgap_verdict.py` also checks these before it gives a `PASS`:

- a project's three commits are the same
- `ci_run_url` is the run that `repository` and `run_id` name
- the run is not more than 30 days old, or in the future

Nothing checks the totals of a `FAIL`, or that the values were copied correctly:
compare them with the run at `ci_run_url`. That page opens only for people with
access to the repository it ran in.

## Changing the format

Add a field to the schema and to this page. If an old reader would misread the
result, also change the value of `schema`. `tests/test_airgap_receipt_schema.py`
fails if the schema and the judge name different projects, fields or passing
values.
