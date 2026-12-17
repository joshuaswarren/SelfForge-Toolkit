#!/usr/bin/env python3
"""bench_disagg.py -- fleet interconnect ledger for the disaggregated
Gen-5 trainer (docs/disaggregated-trainer.md).

Measures the three traffic shapes the coordinator will actually push,
before the coordinator exists:

  1. adapter-sync  -- rsync of a synthetic payload to each worker host
  2. record-tput   -- JSONL append throughput worker -> shared store
  3. verify-leg    -- episode scoring rate on this node (proxy for the
                     24/16 GB verify pool)

Fleet hosts come from --hosts or SF_FLEET as comma-separated
name=ssh-target pairs, e.g.
  SF_FLEET="spark=dgx-spark:22,m1ultra=macstudio:22,m5max=m5max:22"

Every leg is a receipt, not a claim: SKIP entries record *why* a leg
did not run (host unreachable, tool missing) instead of estimating.
"""

import argparse
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import time

SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
            "-o", "StrictHostKeyChecking=accept-new", "-o", "LogLevel=ERROR"]


def run(cmd, timeout=120, input_bytes=None):
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout,
                           input=input_bytes)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return 124, b"", b"timeout"


def ssh(host, remote, timeout=30):
    return run(["ssh", *SSH_OPTS, host, remote], timeout=timeout)


def leg_adapter_sync(host, mb):
    """Push `mb` MB of random bytes to the host's /tmp and pull it back."""
    rc, out, err = ssh(host, "echo ok", timeout=15)
    if rc != 0 or b"ok" not in out:
        return {"verdict": "SKIP", "reason": f"ssh unreachable: {err[:200].decode(errors='replace')}"}
    with tempfile.TemporaryFile() as f:
        # random data defeats compress/zero optimizations -- honest bytes
        f.write(secrets.token_bytes(mb * 1024 * 1024))
        f.flush()
        f.seek(0)
        t0 = time.monotonic()
        rc, _, err = run(
            ["ssh", *SSH_OPTS, host, "cat > /tmp/sf-bench-payload.bin"],
            timeout=max(60, mb * 2), input_bytes=f.read())
        up_s = time.monotonic() - t0
    if rc != 0:
        return {"verdict": "SKIP", "reason": f"push failed: {err[:200].decode(errors='replace')}"}
    t0 = time.monotonic()
    rc, out, _ = ssh(host, "cat /tmp/sf-bench-payload.bin; rm -f /tmp/sf-bench-payload.bin",
                     timeout=max(60, mb * 2))
    down_s = time.monotonic() - t0
    if rc != 0 or len(out) != mb * 1024 * 1024:
        return {"verdict": "SKIP", "reason": "pull failed or size mismatch"}
    return {"verdict": "OK", "mb": mb,
            "up_s": round(up_s, 2), "down_s": round(down_s, 2),
            "up_MBps": round(mb / up_s, 1) if up_s else None,
            "down_MBps": round(mb / down_s, 1) if down_s else None}


def leg_record_tput(host, records):
    """Append `records` rollout-shaped JSONL lines through ssh; the
    shared-store path in production is NFS/ssh -- ssh is the floor."""
    rc, out, err = ssh(host, "echo ok", timeout=15)
    if rc != 0 or b"ok" not in out:
        return {"verdict": "SKIP", "reason": f"ssh unreachable: {err[:200].decode(errors='replace')}"}
    line = json.dumps({"task_id": "t", "policy_version": 0,
                       "tokens": 512, "logp": -1.2, "reward": 1.0}) + "\n"
    payload = (line * records).encode()
    t0 = time.monotonic()
    rc, _, err = run(["ssh", *SSH_OPTS, host,
                      "cat > /tmp/sf-bench-records.jsonl; rm -f /tmp/sf-bench-records.jsonl"],
                     timeout=120, input_bytes=payload)
    s = time.monotonic() - t0
    if rc != 0:
        return {"verdict": "SKIP", "reason": f"write failed: {err[:200].decode(errors='replace')}"}
    return {"verdict": "OK", "records": records, "bytes": len(payload),
            "seconds": round(s, 2),
            "records_per_s": round(records / s) if s else None}


def leg_verify(records):
    """Time local JSONL scoring -- the shape of the verify pool's work.
    Uses eval_heldout's parsing path shape (json per line + arithmetic)."""
    blob = b"\n".join(json.dumps({"id": f"e{i}", "answer": "x",
                                  "response": "  X  " + "y" * 200}).encode()
                      for i in range(records))
    t0 = time.monotonic()
    score = 0
    for line in blob.splitlines():
        r = json.loads(line)
        norm = " ".join(r["response"].casefold().split())
        score += 1 if norm.startswith(r["answer"]) else 0
    s = time.monotonic() - t0
    return {"verdict": "OK", "records": records, "seconds": round(s, 3),
            "records_per_s": round(records / s) if s else None,
            "note": "local CPU proxy; dGPU verify pool runs the same record shape"}


def leg_serve_floor(host):
    """Probe the node's serving stack for a decode floor number."""
    rc, out, err = ssh(host, "command -v mlx_lm.server vllm 2>/dev/null | head -2",
                     timeout=15)
    if rc != 0 or not out.strip():
        return {"verdict": "SKIP", "reason": "no mlx_lm/vllm on PATH"}
    return {"verdict": "SKIP",
            "reason": "serve stack present but a tok/s floor needs a resident "
                      "model -- run the coordinator smoke instead",
            "stack": out.decode().strip().splitlines()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", default=os.environ.get("SF_FLEET", ""),
                    help="comma-separated name=ssh-target pairs")
    ap.add_argument("--payload-mb", type=int, default=300)
    ap.add_argument("--records", type=int, default=2000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    hosts = []
    for spec in a.hosts.split(","):
        spec = spec.strip()
        if spec:
            name, _, target = spec.partition("=")
            hosts.append((name.strip(), target.strip()))

    receipt = {"run": "disagg-fleet", "hosts": [h for h, _ in hosts],
               "payload_mb": a.payload_mb, "started": time.strftime("%FT%TZ", time.gmtime()),
               "legs": {}}
    for name, target in hosts:
        print(f"[bench] {name} ({target}) adapter-sync {a.payload_mb} MB ...")
        receipt["legs"][f"{name}/adapter-sync"] = leg_adapter_sync(target, a.payload_mb)
        print(f"        -> {receipt['legs'][f'{name}/adapter-sync']}")
        print(f"[bench] {name} record-tput {a.records} records ...")
        receipt["legs"][f"{name}/record-tput"] = leg_record_tput(target, a.records)
        print(f"        -> {receipt['legs'][f'{name}/record-tput']}")
        print(f"[bench] {name} serve-floor probe ...")
        receipt["legs"][f"{name}/serve-floor"] = leg_serve_floor(target)
        print(f"        -> {receipt['legs'][f'{name}/serve-floor']}")

    print(f"[bench] local verify-leg proxy {a.records} records ...")
    receipt["legs"]["local/verify-leg"] = leg_verify(a.records)
    print(f"        -> {receipt['legs']['local/verify-leg']}")

    receipt["finished"] = time.strftime("%FT%TZ", time.gmtime())
    out = a.out or f"receipts/disagg-fleet-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(receipt, f, indent=1)
    print(f"[bench] receipt -> {out}")


if __name__ == "__main__":
    main()
