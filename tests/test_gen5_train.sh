#!/usr/bin/env bash
# Gate for the Gen-5 fast local runner (gen5_train.sh) and the RL smoke
# (gen5_rl_dryrun.py). Host-runnable: needs python3 + torch + the committed
# FineEnvs fixtures; no GPU, no downloads, no model weights.
set -u
cd "$(dirname "$0")/.." || exit 1
fails=0
check() {
    if [ "$2" -eq 0 ]; then echo "ok: $1"; else echo "FAIL: $1"; fails=$((fails + 1)); fi
}

# 1. the runner and the smoke parse
bash -n scripts/gen5_train.sh
check "gen5_train.sh parses" $?
python3 -m py_compile scripts/gen5_rl_dryrun.py
check "gen5_rl_dryrun.py compiles" $?

# 2. the dry-run smoke passes on the committed fixtures
python3 scripts/gen5_rl_dryrun.py >/dev/null 2>&1
check "RL dry-run smoke passes" $?

# 3. the CPU-fallback guard: -ngl 0 refused with 44, GPU launch accepted
python3 - <<'EOF'
import sys
sys.path.insert(0, "scripts")
import gen5_rl_dryrun as dr
try:
    dr.assert_no_cpu_fallback(["llama-server", "-ngl", "0", "-m", "x.gguf"])
    raise SystemExit("FAIL: -ngl 0 accepted")
except SystemExit as e:
    assert e.code == 44, e.code
dr.assert_no_cpu_fallback(["llama-server", "-ngl", "999", "-m", "x.gguf"])
try:
    dr.assert_no_cpu_fallback(["llama-bench", "--cpu-moe"])
    raise SystemExit("FAIL: --cpu-moe accepted")
except SystemExit as e:
    assert e.code == 44, e.code
print("guard ok")
EOF
check "-ngl 0 / --cpu-moe refused (44), GPU accepted" $?

# 4. wrapper routing: off-Spark passes through, on-Spark fronts spark_eval.sh
python3 - <<'EOF'
import sys, tempfile
from pathlib import Path
sys.path.insert(0, "scripts")
import gen5_rl_dryrun as dr
with tempfile.TemporaryDirectory() as d:
    tmp = Path(d)
    import shutil as sh
    orig_which, orig_home = sh.which, Path.home
    sh.which = lambda n: None
    Path.home = classmethod(lambda cls: tmp)
    cmd = dr.gpu_launch_command(["llama-server", "-ngl", "999", "-m", "x"])
    assert cmd[0] == "llama-server", cmd
    wrapper = tmp / "spark_eval.sh"
    wrapper.write_text("#!/bin/sh\nexec \"$@\"\n"); wrapper.chmod(0o755)
    sh.which = lambda n: str(wrapper) if n == "spark_eval.sh" else None
    cmd = dr.gpu_launch_command(["llama-server", "-ngl", "999", "-m", "x"])
    assert cmd[0].endswith("spark_eval.sh") and "999" in cmd, cmd
    sh.which, Path.home = orig_which, orig_home
print("wrapper ok")
EOF
check "spark_eval.sh routing (off/on Spark)" $?

# 5. the runner refuses bad invocations with 44
bash scripts/gen5_train.sh --backend bogus >/dev/null 2>&1
[ $? -eq 44 ]; check "unknown backend refused (44)" $?
bash scripts/gen5_train.sh --backend auto >/dev/null 2>&1
[ $? -eq 44 ]; check "missing --model/--gguf refused (44)" $?

# 6. an unknown flag (--ngl 0) is the parser's refusal, not the CPU-fallback scan
bash scripts/gen5_train.sh --backend cuda --gguf /nonexistent.gguf \
     --corpus /nonexistent --out /tmp/g5 --ngl 0 >/dev/null 2>&1
[ $? -eq 44 ]; check "unknown arg --ngl refused by the parser (44)" $?

# ---- launch contracts: a fake nvidia-smi and an argv-recording python3 let the
# runner's real argument handling run with no GPU and no weights ----
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fake="$tmp/bin"; mkdir -p "$fake" "$tmp/models" "$tmp/stub"
printf '#!/bin/sh\necho 24000\n' > "$fake/nvidia-smi"
cat > "$fake/python3" <<'FAKE'
#!/bin/sh
printf '%s\n' "$@" > "$G5_REC"
FAKE
chmod +x "$fake/nvidia-smi" "$fake/python3"
: > "$tmp/models/base.gguf"
corpus="$tmp/corpus"; mkdir -p "$corpus/mlx"
for f in train.jsonl mlx/train.jsonl mlx/valid.jsonl; do echo '{}' > "$corpus/$f"; done
# a runner copy beside a recording train_mac.sh, so the MLX hand-off is observable
cp scripts/gen5_train.sh "$tmp/stub/"
cat > "$tmp/stub/train_mac.sh" <<'STUB'
#!/bin/sh
printf '%s\n' "$@" > "$G5_REC"
echo "ITERS=${ITERS:-unset}" >> "$G5_REC"
STUB
chmod +x "$tmp/stub/train_mac.sh"

run_g5() { rm -f "$tmp/rec"; G5_REC="$tmp/rec" PATH="$fake:$PATH" bash scripts/gen5_train.sh "$@" 2>"$tmp/err"; }
run_stub() { rm -f "$tmp/rec"; G5_REC="$tmp/rec" PATH="$fake:$PATH" bash "$tmp/stub/gen5_train.sh" "$@" 2>"$tmp/err"; }
arg_after() { awk -v k="$1" 'p{print; exit} $0==k{p=1}' "$tmp/rec"; }
declared() { # every --flag handed to the callee must be spelled out in its argparse, never an abbreviation
    local callee=$1 flag; shift
    for flag in "$@"; do grep -qF "\"$flag\"" "$callee" || { echo "undeclared: $flag" >&2; return 1; }; done
}

# 7. --gguf: the callee gets --model <dir> --gguf-file <name>, both spelled out
run_g5 --backend cuda --gguf "$tmp/models/base.gguf" --corpus "$corpus" --out "$tmp/o" --max-steps 7
[ "$(arg_after --model)" = "$tmp/models" ] && [ "$(arg_after --gguf-file)" = "base.gguf" ] \
    && ! grep -qx -- --gguf "$tmp/rec"
check "GGUF path passes --model <dir> --gguf-file <name> (no --gguf abbreviation)" $?
declared scripts/train_gguf_unsloth.py $(grep -- '^--' "$tmp/rec")
check "every flag handed to train_gguf_unsloth.py is a declared argparse flag" $?
[ "$(arg_after --corpus)" = "$corpus/train.jsonl" ] && [ "$(arg_after --max-steps)" = 7 ]
check "GGUF path derives train.jsonl from the corpus dir and forwards --max-steps" $?
run_g5 --backend cuda --gguf "$tmp/models/missing.gguf" --corpus "$corpus" --out "$tmp/o"
[ $? -eq 44 ] && grep -q "not a file" "$tmp/err"; check "missing --gguf file refused (44)" $?

# 8. the corpus is a prepare_corpus.py output dir; each backend derives its own input
run_g5 --backend cuda --model "$tmp/models" --corpus "$corpus" --out "$tmp/o"
[ "$(arg_after --corpus)" = "$corpus/train.jsonl" ]; check "QLoRA path gets <corpus>/train.jsonl" $?
declared scripts/train_qlora.py $(grep -- '^--' "$tmp/rec")
check "every flag handed to train_qlora.py is a declared argparse flag" $?
run_stub --backend mlx --model "$tmp/models" --corpus "$corpus" --out "$tmp/o"
[ "$(sed -n 2p "$tmp/rec")" = "$corpus/mlx" ]; check "MLX path hands train_mac.sh the <corpus>/mlx dir" $?
echo '{}' > "$tmp/lone.jsonl"
run_stub --backend mlx --model "$tmp/models" --corpus "$tmp/lone.jsonl" --out "$tmp/o"
[ $? -eq 44 ] && grep -q "prepare_corpus.py output dir" "$tmp/err"; check "a .jsonl file as --corpus refused (44)" $?
mkdir -p "$tmp/half"; echo '{}' > "$tmp/half/train.jsonl"
run_g5 --backend cuda --model "$tmp/models" --corpus "$tmp/half" --out "$tmp/o"; rc1=$?
mkdir -p "$tmp/halfmlx/mlx"; echo '{}' > "$tmp/halfmlx/mlx/train.jsonl"
run_stub --backend mlx --model "$tmp/models" --corpus "$tmp/halfmlx" --out "$tmp/o"; rc2=$?
[ $rc1 -eq 0 ] && [ $rc2 -eq 44 ]; check "MLX needs mlx/valid.jsonl too (44); QLoRA needs only train.jsonl" $?

# 9. the CPU-fallback scan reads the original argv, not what the parser left over
run_g5 --backend cuda --model "$tmp/models" --corpus "$corpus" --out "runs/x --cpu-moe"
[ $? -eq 44 ] && grep -q "refusing CPU-fallback invocation" "$tmp/err"
check "CPU-fallback text inside a parsed value (--out) refused by the scan (44)" $?
run_g5 --backend cuda --model "-ngl 0" --corpus "$corpus" --out "$tmp/o"
[ $? -eq 44 ] && grep -q "refusing CPU-fallback invocation" "$tmp/err"
check "--model '-ngl 0' refused by the scan (44)" $?

# 10. --max-steps: GGUF forwards it, MLX maps it to ITERS, QLoRA refuses instead of ignoring it
run_stub --backend mlx --model "$tmp/models" --corpus "$corpus" --out "$tmp/o" --max-steps 9
grep -qx "ITERS=9" "$tmp/rec"; check "MLX maps --max-steps to ITERS" $?
run_g5 --backend cuda --model "$tmp/models" --corpus "$corpus" --out "$tmp/o" --max-steps 9
[ $? -eq 44 ] && grep -q "only supported" "$tmp/err"; check "QLoRA: --max-steps refused (44), not silently ignored" $?

# 11. the GGUF path says out loud that it may page to RAM and SSD (offload_layers=auto)
run_g5 --backend cuda --gguf "$tmp/models/base.gguf" --corpus "$corpus" --out "$tmp/o"
grep -q "may page to system RAM" "$tmp/err" && ! grep -q "no swap" "$tmp/err"
check "GGUF path states it may page to system RAM and SSD" $?
run_g5 --backend cuda --model "$tmp/models" --corpus "$corpus" --out "$tmp/o"
! grep -q "may page" "$tmp/err"; check "QLoRA path does not claim paging" $?

# 12. --ttsp-gate: the Stage-0 pre-RL gate is checked before anything launches. The recording
# python3 above would answer "ok" to check-gate, so these runs use a shim that sends ttsp.py to the
# real interpreter and records everything else (the backend launch).
realpy=$(command -v python3)
gfake="$tmp/gbin"; mkdir -p "$gfake"
cp "$fake/nvidia-smi" "$gfake/"
cat > "$gfake/python3" <<GSHIM
#!/bin/sh
case "\$1" in *ttsp.py) exec "$realpy" "\$@";; esac
printf '%s\n' "\$@" > "\$G5_REC"
GSHIM
chmod +x "$gfake/python3"
run_gate() { rm -f "$tmp/rec"; G5_REC="$tmp/rec" PATH="$gfake:$PATH" bash scripts/gen5_train.sh "$@" 2>"$tmp/err"; }
python3 - "$tmp" <<'EOF'
import json, math, sys
sys.path.insert(0, "scripts")
import ttsp
tmp = sys.argv[1]
held = [ttsp.Doc(f"h{i}", "tok " * 40) for i in range(20)]
rep = [ttsp.Doc(f"t{i}", "call " * 30) for i in range(5)]
def ppl(docs, x):
    return ttsp.heldout_perplexity(docs, lambda t: [math.log(x)] * len(t.split()), model_id="m")
man = {"schema": ttsp.CORPUS_SCHEMA, "split_disjoint": True, "n_task_leak_dropped": 0,
       "n_task_ids_audited": 3, "train_tokens": 12_000_000, "token_count_method": "chars/4",
       "beta": 0.1, "replay_token_frac": 0.15, "heldout_doc_set_hash": ttsp.doc_set_hash(held)}
kw = {"base_replay": ppl(rep, 3.0), "tuned_replay": ppl(rep, 3.1),
      "min_heldout_docs": 16, "min_heldout_tokens": 500}
good = ttsp.ttsp_gate(ppl(held, 5.0), ppl(held, 2.0), man, **kw)
bad = ttsp.ttsp_gate(ppl(held, 5.0), ppl(held, 5.0), man, **kw)
tamper = json.loads(json.dumps(bad))
tamper["verdict"] = "PASS"
assert good["verdict"] == "PASS" and bad["verdict"] == "FAIL"
for name, g in (("pass", good), ("fail", bad), ("tamper", tamper)):
    with open(f"{tmp}/gate_{name}.json", "w") as fh:
        fh.write(json.dumps(g))
with open(f"{tmp}/gate_junk.json", "w") as fh:
    fh.write("not json")
EOF
check "gate receipts built (PASS / FAIL / tampered PASS)" $?

bash scripts/gen5_train.sh --dryrun --ttsp-gate "$tmp/gate_pass.json" >"$tmp/out" 2>&1
[ $? -eq 0 ] && grep -q "TTSP gate PASS" "$tmp/out" && grep -q "rl_step ran behind the TTSP gate" "$tmp/out"
check "dry-run behind a PASS gate runs rl_step with require_ttsp_gate" $?
for r in fail tamper junk; do
    bash scripts/gen5_train.sh --dryrun --ttsp-gate "$tmp/gate_$r.json" >"$tmp/out" 2>&1
    [ $? -eq 44 ] && grep -q "TTSP pre-RL gate not passed" "$tmp/out" && ! grep -q "dryrun" "$tmp/out"
    check "dry-run refused (44) before running anything: $r gate" $?
done
bash scripts/gen5_train.sh --dryrun --ttsp-gate "$tmp/missing.json" >/dev/null 2>&1
[ $? -eq 44 ]; check "missing gate file refused (44)" $?
bash scripts/gen5_train.sh --dryrun --ttsp-gate "" >/dev/null 2>&1
[ $? -eq 44 ]; check "empty --ttsp-gate value refused (44), not read as 'no gate'" $?

run_gate --backend cuda --model "$tmp/models" --corpus "$corpus" --out "$tmp/o" --ttsp-gate "$tmp/gate_fail.json"
[ $? -eq 44 ] && [ ! -e "$tmp/rec" ]; check "backend not launched behind a FAIL gate" $?
run_gate --backend cuda --model "$tmp/models" --corpus /nonexistent --out "$tmp/o" --ttsp-gate "$tmp/gate_fail.json"
[ $? -eq 44 ] && grep -q "TTSP pre-RL gate not passed" "$tmp/err"; check "gate refusal comes before the corpus/VRAM preflights" $?
run_gate --backend cuda --model "$tmp/models" --corpus "$corpus" --out "$tmp/o" --ttsp-gate "$tmp/gate_pass.json"
[ $? -eq 0 ] && [ "$(arg_after --corpus)" = "$corpus/train.jsonl" ]; check "backend launches behind a PASS gate with unchanged args" $?
run_gate --backend cuda --model "$tmp/models" --corpus "$corpus" --out "$tmp/o"
[ $? -eq 0 ] && [ -e "$tmp/rec" ]; check "no --ttsp-gate: behaviour unchanged" $?

if [ "$fails" -gt 0 ]; then echo "$fails failure(s)"; exit 1; fi
echo "all Gen-5 runner checks pass"
