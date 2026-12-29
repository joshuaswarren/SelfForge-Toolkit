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

There is no other air-gapped mode. Two limits follow from how it works:

- **Local sockets are blocked too.** Single-process work runs normally. A model
  server on `127.0.0.1`, distributed training, and worker processes that share
  data over sockets do not.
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

These use `urllib` rather than the Hub client. Each was run with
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

A probe is skipped when its package is missing. CI has no `datasets`, so
`load_dataset` is only tested where that is installed. It passed locally with
`datasets` 5.2.0.

The proof is per mechanism, not per site: the gate acts on the syscall, so it
does not matter which line made the call.

The probe for the Fireworks SDK is a stand-in that connects from native code.
The real SDK was run once under the gate: it hung for ten minutes, until it was
killed, without one network attempt.

Not run here: `rift`, `docker` and `gh`. They are covered by the same syscall
block, and the Docker socket by its own test.
