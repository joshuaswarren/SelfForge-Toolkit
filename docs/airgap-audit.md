# Air-gap audit

Which SelfForge code can open an outbound connection, and what happens to it in
air-gapped mode.

## What air-gapped mode is

Run the command under the gate:

```bash
python3 tools/ci_airgap_smoke.py COMMAND [ARG ...]
```

It needs Linux and `strace`. For the command and everything it starts, it

- fails every `connect`, `sendto`, `sendmsg` and `sendmmsg` before the kernel
  acts on it, Unix sockets included, and reports `io_uring` as absent
- sets `HF_HUB_OFFLINE=1`, so Hugging Face loads use the local cache
- sets `SELFFORGE_AIRGAPPED=1`, so generated HTML leaves out CDN assets
- exits non-zero if anything tried to reach the network

There is no other air-gapped mode. Some limits follow from how it works:

- **Local sockets are blocked too.** Single-process work runs normally. A model
  server on `127.0.0.1`, distributed training, and worker processes that share
  data over sockets do not.
- **Only outgoing connections are stopped.** A command that listens can still
  answer a connection that arrives from outside.
- **Two unusual attempts are blocked but not counted:** a connect from a child
  started with `CLONE_UNTRACED`, and an internet address sent to a Unix socket.
- **`HF_HUB_OFFLINE=1` on its own is not an air gap.** See
  [Sites that ignore it](#sites-that-ignore-hf_hub_offline).

## Call sites

```bash
python3 tools/airgap_audit.py --sites   # file:line, mechanism, call
```

190 sites in 88 files on 2026-12-28, based on `290fa75`. Tests and CI workflows are left out.
The scan lists install hints and error text that quote a command, so the
`spawn` count includes some that never run. It cannot see a command supplied at
run time, such as the template `scripts/soup_grid_eval.py` takes, or calls made
inside third-party packages. The gate blocks those as well.

| Mechanism | Sites | Files | In air-gapped mode |
|---|---:|---:|---|
| `from_pretrained` | 55 | 23 | Redirected to a local path or the local cache; never dials |
| `datasets.load_dataset` | 10 | 5 | Redirected to the local cache; never dials |
| `huggingface_hub` download and upload | 5 | 5 | Downloads use the local cache; uploads raise `OfflineModeIsEnabled` |
| `urllib` | 28 | 24 | Blocked at the syscall |
| `httpx` | 14 | 12 | Blocked at the syscall |
| `http.client`, `socket` | 2 | 2 | Blocked at the syscall |
| Fireworks SDK | 1 | 1 | Hangs before it dials: its event loop needs a local socket, which is blocked |
| Spawned programs (`curl`, `git`, `ssh`, `pip`, `hf`, `gh`, `rift`, `docker`, `vllm`, `llama-server`) | 70 | 31 | Blocked at the syscall, in the child process |
| Browser: dashboard | 2 | 2 | Same origin only, enforced by `connect-src 'self'` |
| Browser: comparison report | 3 | 1 | Left out of the page |

`docker build` pulls images through a daemon that runs outside the gate. It is
covered because the gate also blocks the Unix socket to that daemon.

### Fixed cloud hosts

These contact a named host whatever the arguments.

| Host | Where |
|---|---|
| `huggingface.co` | `scripts/colab_r5_muse_glimmer_sft_heretic.py`, `scripts/colab_r6_muse_glimmer_heretic_full.py`, `scripts/muse_glimmer_heretic_abliterate.py`, `scripts/nemotron_cascade_heretic_abliterate.py`, `scripts/gen6_pipeline.py` (`--check-hf-online`), `scripts/gguf_delta_graft.py`, `selfforge/tensor_xray.py` (`--api` changes it) |
| `datasets-server.huggingface.co` | `vendor/tool-eval-bench/tool_eval_bench/plugins/hf_utils.py` |
| `files.commontraces.org` | `scripts/commontraces_watch.py` |
| Fireworks API | `selfforge/fireworks_free.py` |
| `api.openai.com` | `vendor/agent-injection-bench/aib/adapters/openai_compat.py`, only when no base URL is given; `scripts/agent_injection_bench.py` always gives one |
| CloudRift, GitHub | `scripts/cloudrift_gen5.sh`, `scripts/cloudrift_vm_run.sh`, `tools/ci-squeal-install.sh` |

The other `urllib` and `httpx` sites call a model server whose address the
caller supplies.

### Sites that ignore `HF_HUB_OFFLINE`

These use `urllib` or `http.client` rather than the Hub client. Each was run with
`HF_HUB_OFFLINE=1` and still tried to connect; the gate stopped it.

- `commontraces_watch.fetch_bytes`
- `muse_glimmer_heretic_abliterate.fetch_config`
- `nemotron_cascade_heretic_abliterate.fetch_config`
- `gen6_pipeline.check_hf_auth(online=True)`
- `gguf_delta_graft._remote_chunks`
- `tensor_xray inspect`
- `fireworks_free._read_resource`
- `hf_utils.download_rows_paginated`, which is also the fallback when
  `load_dataset` fails, as it does offline with nothing cached

## Fixed by this audit

Comparison reports from `tool_eval_bench` loaded Tailwind, Font Awesome and
Google Fonts from public CDNs when opened. The browser runs outside the gate, so
the gate could not stop it. Reports made in air-gapped mode now leave those
assets out. The content is complete, but the layout is plain.

## Evidence

`tests/test_airgap_audit.py` runs each process-side mechanism twice against a
listener on the same machine. The normal run has to connect, or the probe proves
nothing. The gated run must not. A mechanism the scan finds without a probe
fails the suite.

A probe is skipped when its package is missing. The `ci` workflow has no
`datasets`, so `load_dataset` is probed in the `airgap-egress-log` workflow,
which installs it and fails if a probe cannot run.

The proof is per mechanism, not per site: the gate acts on the syscall, so it
does not matter which line made the call.

The probe for the Fireworks SDK is a stand-in that connects from native code.
The real SDK was run once under the gate: it hung for ten minutes, until it was
killed, without one network attempt.

Not run here: `rift`, `docker` and `gh`. They are covered by the same syscall
block, and the Docker socket by its own test.

## Egress log across projects

```bash
python3 tools/airgap_log.py --out egress.jsonl \
  --repo selfforge=. --repo remnic=../remnic \
  --repo coreglass=../coreglass --repo neuralsplice=../neuralsplice
```

This scans each checkout, runs the probes, and writes one JSON line per call
site: project, commit, path, line, mechanism, call, `state` and `evidence`. The
state is `blocked` when that mechanism's probes ran here and were stopped,
`outside` when the gate cannot reach the code, and `unproven` when no probe ran.
Any `unproven` site fails the command.

The `airgap-egress-log` workflow runs it daily on the four public projects and
keeps the log as an artifact. Darkhorse is private, so its own CI runs the tool
and its list stays there.

| Project | Commit | Egress points | Blocked | Outside the gate |
|---|---|---:|---:|---:|
| SelfForge | with this tool added | 196 | 191 | 5 |
| Remnic | `c1fddab` | 227 | 217 | 10 |
| Coreglass | `0cbc928` | 16 | 16 | 0 |
| NeuralSplice | `07e81b9` | 296 | 293 | 3 |

What to know before relying on it:

- **It says what the gate does, not what each product does alone.** Unless a
  project has its own air-gapped mode, its call sites are only blocked when it
  runs under the gate.
- **Outside the gate** means pages that run in a browser. In Remnic these are
  its own dashboards; in NeuralSplice, a documentation page that loads Google
  Fonts.
- **Go, Zig, C and Qt share one probe**, a direct `connect` system call. No Go or
  Zig program was run.
- **A client is one site, where it is made.** The requests it sends later are
  not listed, so the counts are ways out, not numbers of requests.
- **The list includes some lines that never connect**, such as a table that
  names `ssh`, an error message that quotes a command, or a `urllib` helper that
  only converts a path. Counting too many is the safer mistake.
- **The list can miss a site.** Python clients come from a table of known
  libraries, and JavaScript, Go, Zig, C, QML, Swift and Kotlin are matched by
  pattern. A command whose name is held in a variable is not listed. A site the
  list misses is still blocked when it runs under the gate.

To list what one run tried to reach, use
`tools/ci_airgap_smoke.py --log blocked.jsonl COMMAND`. It appends each blocked
call with its address.

## The CI receipt

The `airgap_audit_selfforge` step in `ci.yml` runs the Gen-5 smoke, a
`fineenvs.py --offline` build and a tiny Qwen inference under the gate, on every
pull request and push to main. It fails the build on any outbound attempt and
uploads a JSON receipt, `airgap-audit-selfforge`, whether it passes or fails.
`tools/ci_airgap_smoke.py --receipt receipt.json COMMAND` writes the same file
for any command:

- `offline_flags`: the offline settings the command ran with
- `outbound_cloud_calls`: how many outbound calls were attempted, all of them blocked. It
  is `null`, and the run fails, if they could not be counted
- `calls`: the syscall, address, port and trace line of each
- `verdict`: `PASS` only if there were no calls and the command succeeded

The receipt covers what those commands ran, not every script in the repository.

## The five projects together

`tools/airgap_stack_smoke.py` runs SelfForge, NeuralSplice, Remnic, Darkhorse
and Coreglass in one network namespace whose only interface is loopback:

1. SelfForge makes a tiny model and serves it.
2. NeuralSplice puts its native door in front of that model.
3. Remnic's built server stores a memory and recalls it.
4. Darkhorse recalls from Remnic, asks the model through the door, and sends the
   turn back to Remnic. The step passes only if the recalled memory reached the
   SelfForge model.
5. Coreglass scans the model's weights and times the door against the model.

```bash
python3 tools/airgap_stack_smoke.py --receipt receipt.json \
  --repo remnic=../remnic --repo darkhorse=../darkhorse \
  --repo coreglass=../coreglass --repo neuralsplice=../neuralsplice
```

Remnic's server and NeuralSplice's `splice-engine-door` must be built first. The
receipt has one `verdict`, one `outbound_cloud_calls`, and the commit, verdict
and calls of each project. The count is `null`, and the run fails, if attempts
could not be counted. After writing the receipt the tool reads it back, and
fails the run if `outbound_cloud_calls` is missing or not 0, in total or for any
project that ran.

`--selfforge-receipt FILE` adds the receipt described under
[The CI receipt](#the-ci-receipt) to SelfForge's row, as `egress_receipt`, and
adds its calls to SelfForge's count and the total. The run fails if the file is
missing, has no count, counts a call, or did not pass. `--remnic-receipt FILE`
does the same with the receipt of Remnic's own audit
(`node scripts/airgap-smoke.mjs --receipt FILE` in Remnic). It also fails the run
if that receipt is for another commit than the Remnic checkout in the run.
`--neuralsplice-receipt FILE` does this for NeuralSplice's own audit
(`python3 tools/airgap_smoke.py --require-native-door --json FILE` in
NeuralSplice), and also fails the run if that audit skipped a step. That audit
does not write its commit, so add it to the file as `commit` first.
`--coreglass-receipt FILE` does this for Coreglass's own audit
(`python3 -m tools.ci.airgap_audit --require-isolated-network --out FILE` in
Coreglass), which does not write its commit either.

Darkhorse is private, so the run of all five is in its own CI. The
`g16/five-component-smoke` job here (workflow `airgap-stack-smoke`) runs the
other four with their own egress receipts. It uses
`--without-darkhorse` and requires
`--darkhorse-receipt data/receipts/darkhorse_airgap.json`. The job
fails if the record is missing, more than 30 days old, shows an outbound call,
or does not show a passing audit and smoke at the same commit. On success the
stack receipt still says `INCOMPLETE`, not `PASS`, because Darkhorse didn't
run in the shared namespace. Its recorded audit is listed separately under
`components.darkhorse.recorded_egress`. The job runs daily and on every pull
request.

The job then repeats the run five times, each time with one of the five receipts
deleted. Each run must exit 2 and name only the project whose receipt is missing.

## One verdict from the five receipts

Each project also has its own egress audit, which reaches code the shared run
does not. On every pull request, the `g16/airgap-verdict` check reads the five
receipts even if the smoke job failed. The script's exit status sets the check
result. The job summary and the `airgap-verdict` artifact show the overall
`PASS` or `FAIL` and each project's result:

```bash
python3 tools/airgap_verdict.py RECEIPT_DIR --out verdict.json \
  --smoke airgap-stack-receipt.json \
  --recorded darkhorse=data/receipts/darkhorse_airgap.json
```

It fails, and names the project, if any receipt is missing, is of the wrong kind,
has no count, counts a call, or says its audit did not pass. `--smoke` is the
receipt of the shared run above. The verdict also fails for a project whose smoke
there was skipped or did not pass, or whose own receipt is for another commit than
the smoke tested. NeuralSplice's and Coreglass's audits do not write their commit,
so the workflow adds it from the checkout they ran in.

The same check then runs `tests/test_airgap_verdict.py`. It gives each project in
turn one outbound call, a missing receipt, a skipped smoke and another commit, and
expects exit 1 with only that project failing. The clean five must exit 0.

SelfForge, NeuralSplice, Remnic and Coreglass are audited in that workflow run.
**Darkhorse is not:** its receipt is copied from a run of its private CI, and the
verdict names that run and its date. The verdict fails when the copy is more than
30 days old. To renew it, take `darkhorse.json` from the "print the egress
receipts" step of a passing `airgap-stack-smoke` run in Darkhorse, and put its
`schema`, `verdict`, `outbound_cloud_calls` and `commit` under `receipt` in
`data/receipts/darkhorse_airgap.json`, with that run's `run_id` and start time.
Under `smoke`, put the `verdict` and `commit` of the `darkhorse` row in the
"print the receipt" step of the same run.
The other fields stay out because this repository is public.

## The daily receipt

The `airgap-stack-smoke` workflow runs every day at 09:37 UTC. After the verdict,
pass or fail, its `g16/record-receipt` job writes one receipt with
`tools/airgap_record.py` and commits it as `five_component_smoke.json` on the
[`airgap-receipts`](https://github.com/joshuaswarren/SelfForge-Toolkit/commits/airgap-receipts)
branch. Each run is one commit, and its subject starts with `PASS` or `FAIL`:

```bash
git fetch origin airgap-receipts
git log --format='%cs %s' FETCH_HEAD
git show FETCH_HEAD:five_component_smoke.json
```

It is `PASS` only if the smoke and verdict jobs both succeeded and all five
projects passed with zero outbound calls. Otherwise it is `FAIL`, and `problems`
says why. Darkhorse's row is the recorded run described above, as its `source`
says. A run started by hand on `main` is recorded too; `event` tells them apart.
Pull requests record nothing. A day without a commit is not a pass: the workflow
didn't start, was cancelled, or couldn't write or push the receipt.

The receipts have their own branch because `main` accepts no direct pushes. If
the branch is ever deleted, the job fails until it is created again.

## One run of all five, recorded

`data/receipts/five_component_airgap.json` records one run of all five on
Darkhorse's self-hosted runner, with no network. It has the run's URL, each
project's row in the shared smoke with the commit it tested, and the fields of its
own egress receipt that the verdict reads.
[airgap-integration-receipt.md](airgap-integration-receipt.md) describes every
field and links the schema. As above, NeuralSplice's and
Coreglass's audits do not write their commit, so it is the one checked out for
them in that job. The same tool judges the file, by the same rules:

```bash
python3 tools/airgap_verdict.py data/receipts/five_component_airgap.json
```

Darkhorse's workflow pins the other four projects, so their commits are on their
main branches but are not the newest. The verdict fails once the run is more than
30 days old. The run's page opens only for people with access to Darkhorse.

## Limits of the shared run

What it does not show:

- The model is random and tiny. This tests the wiring, not the answers.
- It drives Darkhorse's Remnic client and NeuralSplice backend, not the desktop
  daemon.
- A UDP socket that connects and never sends is not counted, nor is a Unix
  socket to a daemon on the host.
