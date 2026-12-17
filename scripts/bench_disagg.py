#!/usr/bin/env python3
"""bench_disagg.py -- fleet interconnect ledger for the disaggregated
Gen-5 trainer (docs/disaggregated-trainer.md).

Measures the traffic shapes the coordinator will actually push, before
the coordinator exists:

  1. adapter-sync  -- a random payload streamed to each worker host over
     one ssh connection and pulled back (an ssh-stream floor, not rsync:
     no delta, no compression)
  2. record-tput   -- rollout-shaped JSONL streamed over one ssh
     connection for a fixed duration (`cat | wc -c` remote side: no
     remote disk), minus a measured `ssh true` baseline -> bytes/s and
     records/s
  3. verify-leg    -- local JSON parse + normalize rate on this node
     (a CPU proxy for the verify pool's scoring shape)
  4. serve-floor   -- presence probe for a serving stack only; it never
     produces a decode number

Fleet hosts come from --hosts or SF_FLEET as comma-separated
name=ssh-target pairs, e.g.
  SF_FLEET="spark=dgx-spark:22,m1ultra=macstudio:22,m5max=m5max:22"

Every leg is a receipt, not a claim: SKIP entries record *why* a leg
did not run (host unreachable, tool missing) instead of estimating.

Trust note: SSH_OPTS uses StrictHostKeyChecking=accept-new, which
trusts a first-seen host key. Acceptable on a lab fleet of known hosts;
it does not authenticate a host it has never seen.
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


def mktemp_remote(host, pattern):
    """One mktemp on the remote; returns the path or None."""
    rc, out, _ = ssh(host, f"mktemp {pattern}", timeout=15)
    if rc != 0:
        return None
    path = out.decode().strip().splitlines()[-1] if out.strip() else ""
    return path or None


def leg_adapter_sync(host, mb):
    """Stream `mb` MB of random bytes to a mktemp'd file on the host and
    pull it back over the same kind of connection. Random data defeats
    cipher-side zero/compression shortcuts -- honest bytes. The payload
    lands on the remote /tmp, so the leg first checks free space there
    and SKIPs rather than fill a small tmpfs."""
    rc, out, err = ssh(host, "echo ok", timeout=15)
    if rc != 0 or b"ok" not in out:
        return {"verdict": "SKIP", "reason": f"ssh unreachable: {err[:200].decode(errors='replace')}"}
    rc, out, _ = ssh(host, "df -Pk /tmp | awk 'NR==2{print $4}'", timeout=15)
    free_mb = int(out.strip()) // 1024 if rc == 0 and out.strip().isdigit() else None
    if free_mb is not None and free_mb < mb * 2:
        return {"verdict": "SKIP", "reason": f"remote /tmp has {free_mb} MB free < {mb * 2} MB needed"}
    path = mktemp_remote(host, "/tmp/sf-bench-payload.XXXXXX")
    if not path:
        return {"verdict": "SKIP", "reason": "remote mktemp failed"}
    try:
        with tempfile.TemporaryFile() as f:
            f.write(secrets.token_bytes(mb * 1024 * 1024))
            f.flush()
            f.seek(0)
            t0 = time.monotonic()
            rc, _, err = run(["ssh", *SSH_OPTS, host, f"cat > {path}"],
                             timeout=max(60, mb * 2), input_bytes=f.read())
            up_s = time.monotonic() - t0
        if rc != 0:
            return {"verdict": "SKIP", "reason": f"push failed: {err[:200].decode(errors='replace')}"}
        t0 = time.monotonic()
        rc, out, _ = ssh(host, f"cat {path}", timeout=max(60, mb * 2))
        down_s = time.monotonic() - t0
        if rc != 0 or len(out) != mb * 1024 * 1024:
            return {"verdict": "SKIP", "reason": "pull failed or size mismatch"}
        return {"verdict": "OK", "mb": mb,
                "up_s": round(up_s, 2), "down_s": round(down_s, 2),
                "up_MBps": round(mb / up_s, 1) if up_s else None,
                "down_MBps": round(mb / down_s, 1) if down_s else None}
    finally:
        ssh(host, f"rm -f {path}", timeout=15)


def leg_record_tput(host, seconds):
    """Stream rollout-shaped JSONL lines over one ssh connection for
    `seconds` of wall time. The remote side is `cat | wc -c`: nothing is
    written to remote disk (no tmpfs fill at link rate), and the remote
    returns the byte count on the same connection. A measured
    `ssh true` baseline is subtracted so connection setup is not
    reported as throughput."""
    t0 = time.monotonic()
    rc, _, err = ssh(host, "true", timeout=15)
    base_s = time.monotonic() - t0
    if rc != 0:
        return {"verdict": "SKIP", "reason": f"ssh unreachable: {err[:200].decode(errors='replace')}"}
    line = (json.dumps({"task_id": "t", "policy_version": 0,
                        "tokens": 512, "logp": -1.2, "reward": 1.0}) + "\n").encode()
    chunk = line * 1024
    p = subprocess.Popen(["ssh", *SSH_OPTS, host, "cat | wc -c"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    written = 0
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < seconds:
            p.stdin.write(chunk)
            p.stdin.flush()
            written += len(chunk)
    except BrokenPipeError:
        pass
    try:
        p.stdin.close()
    except BrokenPipeError:
        pass
    try:
        out = p.stdout.read()
        rc = p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
        out, rc = b"", -9
    s = time.monotonic() - t0
    landed = int(out.strip()) if rc == 0 and out.strip().isdigit() else 0
    if rc != 0 or landed == 0:
        return {"verdict": "SKIP", "reason": f"write failed (rc={rc})"}
    transfer_s = max(s - base_s, 1e-3)
    records = landed // len(line)
    return {"verdict": "OK", "seconds": round(s, 2),
            "baseline_s": round(base_s, 2),
            "bytes": landed, "records": records,
            "bytes_per_s": round(landed / transfer_s) if landed else None,
            "records_per_s": round(records / transfer_s) if records else None}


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
    """Probe whether a serving stack exists on the node. Always SKIP:
    a tok/s decode floor needs a resident model, which this ledger does
    not install -- it records that the number is not produced here."""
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
    ap.add_argument("--seconds", type=float, default=5,
                    help="write duration for the record-tput leg")
    ap.add_argument("--records", type=int, default=200000,
                    help="record count for the local verify-leg proxy")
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
        print(f"[bench] {name} record-tput {a.seconds}s write ...")
        receipt["legs"][f"{name}/record-tput"] = leg_record_tput(target, a.seconds)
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
