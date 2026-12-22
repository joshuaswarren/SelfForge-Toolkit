# commontraces watch harvester

`scripts/commontraces_watch.py` polls the public commontraces export index
(`https://files.commontraces.org/exports/index.jsonl.gz`) and mirrors only
high-signal coding-agent traces into a local directory. It is **watch-only**:
the only request it makes is an HTTP `GET` of the index and of trace files
listed in it; there is no upload or contribute path.

## High-signal filter

The index row must pass, before any trace file is fetched:

- `kind == "trace"` and `outcome == "worked"` (`--allowed-outcomes` is not exposed on the CLI; it is a `run_poll` kwarg)
- `steps >= 12` (`--min-steps`)
- `20000 <= bytes <= 24000000` (`--min-bytes` / `--max-bytes`)

## Canary-redaction eval gate

`canary_eval()` plants one canary per pattern in the secret scanner
(API keys, GitHub/Slack/Google tokens, private-key blocks, JWTs, bearer
tokens, URL passwords, home paths, emails, `CANARY-*` tokens) and requires
that the scan finds every one and that a rescan of the redacted copy finds
nothing. `poll` refuses to fetch anything when the gate fails.

Each downloaded trace is gated with `gate_trace()`: the stored copy is the
redacted text (`[REDACTED:<kind>]`), and a trace with any residual finding
is rejected and never written.

## Watch-only mirror discipline

A trace whose id drops out of a later index is deleted from `traces/` on the
next poll (the site removes a trace after someone takes it down). Only GET
requests exist in the module — see `fetch_bytes()`.

## Usage

```bash
python3 scripts/commontraces_watch.py eval-gate --out gate.json
python3 scripts/commontraces_watch.py poll --out-dir harvest/commontraces
```

`poll` writes:

- `state.json` — accepted ids + metadata, poll timestamp, index sha256
- `receipt.json` — one poll's summary (index rows, high-signal count, new
  acceptances, prunes, rejections, gate result)
- `traces/<id>.jsonl` — redacted trace bodies
