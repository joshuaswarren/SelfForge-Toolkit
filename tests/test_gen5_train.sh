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

# 6. the runner refuses a CPU-fallback invocation it is handed
bash scripts/gen5_train.sh --backend cuda --gguf /nonexistent.gguf \
     --corpus /nonexistent.jsonl --out /tmp/g5 --ngl 0 >/dev/null 2>&1
[ $? -eq 44 ]; check "CPU-fallback args refused (44)" $?

if [ "$fails" -gt 0 ]; then echo "$fails failure(s)"; exit 1; fi
echo "all Gen-5 runner checks pass"
