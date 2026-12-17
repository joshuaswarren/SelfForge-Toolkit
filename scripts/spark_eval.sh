#!/usr/bin/env bash
# spark_eval.sh - the only sanctioned way to launch an eval/bench GPU job
# (llama-server, llama-bench, llama-perplexity, ...) on DGX Spark.
#
# Wraps the mandatory Spark GPU preflight guard (Joshua #13459):
#   * hard-refuses CPU-only launches (-ngl 0) unless ALLOW_CPU_ONLY_EVAL=1
#     was explicitly approved for the run, and
#   * hard-refuses when free UMA RAM is below the requirement, instead of
#     silently swapping or falling back to CPU.
# On pass, execs the command so signals and exit codes propagate.
#
# Usage: REQ_GB=38 spark_eval.sh <command> [args...]
#   REQ_GB - free-RAM requirement passed to the preflight (default 38).
set -euo pipefail

REQ_GB="${REQ_GB:-38}"

PREFLIGHT="$(command -v spark-gpu-preflight.sh 2>/dev/null || true)"
if [ -z "$PREFLIGHT" ] && [ -x "${HOME}/.local/bin/spark-gpu-preflight.sh" ]; then
  PREFLIGHT="${HOME}/.local/bin/spark-gpu-preflight.sh"
fi
if [ -z "${PREFLIGHT:-}" ] || [ ! -x "$PREFLIGHT" ]; then
  echo "spark_eval: spark-gpu-preflight.sh not found in PATH or" \
       "~/.local/bin - refusing to launch GPU eval/bench jobs unguarded" \
       "on Spark" >&2
  exit 44
fi

for arg in "$@"; do
  case "$arg" in
    llama-server|llama-bench|llama-perplexity|llama-imatrix|llama-quantize)
      job="$arg"; break ;;
  esac
done
[ -n "${job:-}" ] || { echo "spark_eval: no known GPU job in args" >&2; exit 44; }

"$PREFLIGHT" "$REQ_GB" "$@"

echo "spark_eval: preflight OK, exec: $*"
exec "$@"
