#!/usr/bin/env bash
# Gen-5 CloudRift launcher. Rents a GPU VM on CloudRift (RTX PRO 6000
# 96 GB or 2x H100/H200), pushes scripts/cloudrift_vm_run.sh to it, runs
# the FineEnvs -> train -> eval -> HF-upload pipeline, fetches the
# receipts, then terminates the instance. The instance is terminated on
# every exit path: normal end, error, Ctrl-C, and (via a detached
# watchdog) even if this launcher is killed outright.
#
# Requires: rift CLI (curl -L https://cloudrift.ai/install-rift.sh | sh)
#           credentials via `rift configure` or CLOUDRIFT_API_KEY
#           ssh public key (~/.ssh/id_ed25519.pub or --ssh-public-key)
#
# Usage:
#   scripts/cloudrift_gen5.sh --dry-run                 # print the plan
#   scripts/cloudrift_gen5.sh --sweep                   # kill zombies, exit
#   scripts/cloudrift_gen5.sh                           # full run, auto shape
#   scripts/cloudrift_gen5.sh --instance-type 2x-h100 --ref pull/16/head
#
# Env:
#   SF_MODEL        base model (default Qwen/Qwen4-35B-A3B)
#   SF_REF          git ref the VM clones (default main; pull/16/head works)
#   SF_STAGES       comma subset of dataset,train,rl,eval,upload
#   SF_HF_REPO      HF repo for the upload stage (needs HF_TOKEN)
#   HF_TOKEN        HF write token, upload stage only
#   SF_EXTRA_CMD    optional command run on the VM after train, before
#                   eval -- where the merged CHORUS-GRAD/Nibbling/ICVL
#                   wiring plugs in without changing this script
#   SF_REPLAY_SRC   optional LOCAL .jsonl file or dir of general/coding
#                   replay rows; uploaded to the VM and forwarded as
#                   SF_REPLAY_POOL so the dataset stage runs gen6_dataset.py
#                   (0.30 anchor floor — prevents the Gen-5 forgetting
#                   regression)
#   SF_REPLAY_POOL  VM-side path to an already-uploaded replay pool
#                   (alternative to SF_REPLAY_SRC)
#   SF_REPLAY_FRAC  replay anchor share (default 0.30)
#   SF_WATCHDOG_AFTER  watchdog seconds override (tests only)
set -euo pipefail

TAG=selfforge-gen5
NAME=""
VTYPE=auto
IMAGE=${SF_VM_IMAGE:-}
REF=${SF_REF:-main}
MODEL=${SF_MODEL:-Qwen/Qwen4-35B-A3B}
STAGES=${SF_STAGES:-dataset,train,rl,eval,upload}
HF_REPO=${SF_HF_REPO:-}
PUBKEY=${SF_SSH_PUBKEY:-}
MAX_HOURS=${SF_MAX_HOURS:-8}
DATACENTERS=()
DRY_RUN=0
SWEEP=0
LOCAL_OUT=runs

die() { echo "cloudrift_gen5: $*" >&2; exit 44; }
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

usage() { sed -n '2,30p' "$0"; exit "${1:-0}"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --instance-type) VTYPE=$2; shift 2 ;;
    --image) IMAGE=$2; shift 2 ;;
    --ref) REF=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --stages) STAGES=$2; shift 2 ;;
    --hf-repo) HF_REPO=$2; shift 2 ;;
    --ssh-public-key) PUBKEY=$2; shift 2 ;;
    --max-hours) MAX_HOURS=$2; shift 2 ;;
    --datacenter) DATACENTERS+=("$2"); shift 2 ;;
    --name) NAME=$2; shift 2 ;;
    --out) LOCAL_OUT=$2; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --sweep) SWEEP=1; shift ;;
    -h|--help) usage 0 ;;
    *) die "unknown arg $1" ;;
  esac
done

RIFT=${RIFT:-rift}
INSTANCE_ID=""
WATCHDOG_PID=""

terminate_instance() {
  [ -n "$INSTANCE_ID" ] || return 0
  log "terminating $INSTANCE_ID (stops billing)"
  "$RIFT" instance terminate "$INSTANCE_ID" --yes --wait 2>/dev/null \
    || "$RIFT" instance terminate "$INSTANCE_ID" --yes 2>/dev/null \
    || echo "WARN: terminate failed for $INSTANCE_ID -- run: $0 --sweep" >&2
  INSTANCE_ID=""
}

cleanup() {
  rc=$?
  terminate_instance
  [ -n "$WATCHDOG_PID" ] && kill "$WATCHDOG_PID" 2>/dev/null || true
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# --- preflight -------------------------------------------------------------
command -v "$RIFT" >/dev/null 2>&1 || die "rift CLI not found: curl -L https://cloudrift.ai/install-rift.sh | sh"

if [ "$SWEEP" = 1 ]; then
  log "sweeping $TAG-tagged instances"
  tagged=$("$RIFT" instance list --json 2>/dev/null | python3 -c '
import json,sys
try: rows=json.load(sys.stdin)
except Exception: rows=[]
rows=rows if isinstance(rows,list) else rows.get("instances",rows.get("data",[]))
for r in rows:
    if isinstance(r,dict) and "'"$TAG"'" in json.dumps(r.get("tags",[])):
        print(r.get("id") or r.get("instance_id") or "")
' || true)
  if [ -z "$tagged" ]; then
    echo "no $TAG-tagged instances found"; exit 0
  fi
  echo "$tagged" | while read -r id; do
    [ -n "$id" ] || continue
    echo "terminating zombie $id"
    "$RIFT" instance terminate "$id" --yes || true
  done
  exit 0
fi

[ -n "$IMAGE" ] || die "--image or SF_VM_IMAGE required (VM image URL; see rift docs / recipe catalog)"
[ -f "$PUBKEY" ] || { for k in ~/.ssh/id_ed25519.pub ~/.ssh/id_rsa.pub; do
                        [ -f "$k" ] && PUBKEY=$k && break; done; }
[ -n "$PUBKEY" ] && [ -f "$PUBKEY" ] || die "no ssh public key: pass --ssh-public-key"

HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "$HERE/cloudrift_vm_run.sh" ] || die "scripts/cloudrift_vm_run.sh missing"
# Normalize trailing slashes first: 'path/to/pool/' would pass -L against the
# resolved target and hide a symlinked dir.
if [ -n "${SF_REPLAY_SRC:-}" ]; then
  while [ "${#SF_REPLAY_SRC}" -gt 1 ] \
    && [ "${SF_REPLAY_SRC%/}" != "$SF_REPLAY_SRC" ]; do
    SF_REPLAY_SRC=${SF_REPLAY_SRC%/}
  done
fi
[ -z "${SF_REPLAY_SRC:-}" ] || [ -e "$SF_REPLAY_SRC" ] \
  || die "SF_REPLAY_SRC not found: $SF_REPLAY_SRC"
[ -z "${SF_REPLAY_SRC:-}" ] || [ ! -L "$SF_REPLAY_SRC" ] \
  || die "SF_REPLAY_SRC must not be a symlink: $SF_REPLAY_SRC"
if [ -n "${SF_REPLAY_FRAC:-}" ]; then
  awk -v f="$SF_REPLAY_FRAC" 'BEGIN{exit !(f+0==f && f>=0.30 && f<1.0)}' \
    || die "SF_REPLAY_FRAC must be a finite fraction in [0.30,1.0): $SF_REPLAY_FRAC"
fi
# Validate the replay pool fully before renting: regular non-symlink source,
# non-empty, and for dirs at least one regular top-level *.jsonl. Only those
# files are uploaded — never the rest of a directory.
POOL_MEMBERS=""
if [ -n "${SF_REPLAY_SRC:-}" ]; then
  src_parent=$(dirname -- "$SF_REPLAY_SRC")
  src_base=$(basename -- "$SF_REPLAY_SRC")
  if [ -d "$SF_REPLAY_SRC" ]; then
    POOL_MEMBERS=$(find "$SF_REPLAY_SRC" -mindepth 1 -maxdepth 1 -type f \
                     -name '*.jsonl' -size +0c -printf '%f\n' | sort \
                   | awk -v b="$src_base" '{print b "/" $0}')
    [ -n "$POOL_MEMBERS" ] || \
      die "SF_REPLAY_SRC has no regular *.jsonl files: $SF_REPLAY_SRC"
  else
    case $src_base in
      *.jsonl) ;;
      *) die "SF_REPLAY_SRC must be a .jsonl file or a dir of them: $SF_REPLAY_SRC" ;;
    esac
    [ -s "$SF_REPLAY_SRC" ] || die "SF_REPLAY_SRC is empty: $SF_REPLAY_SRC"
    POOL_MEMBERS=$src_base
  fi
fi
# The VM-side runner must come from the pinned ref — pushing the sibling file
# means a stale local checkout silently runs an old orchestrator (Gen-5 run5
# lost the adapter-early-upload safeguard this way). Fall back loudly.
VM_RUN_FILE=$(mktemp /tmp/sf-vmrun.XXXXXX.sh)
VM_RUN_SRC=""
# Refresh the tracking ref when REF names a branch — local branches and local
# `main` are routinely stale (a bare `main` here resolved 30 lines behind).
git -C "$HERE/.." fetch -q origin \
  "+refs/heads/$REF:refs/remotes/origin/$REF" 2>/dev/null || true
for r in "origin/$REF" "$REF"; do
  if git -C "$HERE/.." show "$r:scripts/cloudrift_vm_run.sh" >"$VM_RUN_FILE" 2>/dev/null \
     && [ -s "$VM_RUN_FILE" ]; then VM_RUN_SRC="ref $r"; break; fi
done
if [ -z "$VM_RUN_SRC" ]; then
  cp "$HERE/cloudrift_vm_run.sh" "$VM_RUN_FILE"
  VM_RUN_SRC="LOCAL $HERE (ref $REF not resolvable — possible skew!)"
fi
NAME=${NAME:-$TAG-$(date -u +%m%d-%H%M)}

# --- pick instance type ------------------------------------------------------
if [ "$VTYPE" = auto ]; then
  catalog=$("$RIFT" instance-type list --service vm 2>/dev/null \
            || "$RIFT" instance-type list --service vm --json 2>/dev/null) \
    || die "instance-type list failed (credentials? rift configure)"
  # preference order: multi-GPU H200, H200, multi-GPU H100, H100, 6000-class
  cands=$(printf '%s\n' "$catalog" \
          | grep -oiE '[a-z0-9._-]*(h200|h100|rtx[-.]?pro[-.]?6000|rtx6000|6000)[a-z0-9._-]*' \
          | sort -u || true)
  for pat in 'h200.*(x2|\.2|2x)|(x2|2x)[^ ]*h200' 'h200' \
             'h100.*(x2|\.2|2x)|(x2|2x)[^ ]*h100' 'h100' '6000'; do
    VTYPE=$(printf '%s\n' "$cands" | grep -iE "$pat" | head -1 || true)
    [ -n "$VTYPE" ] && break
  done
  [ -n "$VTYPE" ] || die "no H100/H200/RTX-6000 variant in instance-type list; pass --instance-type"
fi

log "plan: name=$NAME type=$VTYPE model=$MODEL ref=$REF stages=$STAGES max=${MAX_HOURS}h"
log "image=$IMAGE pubkey=$PUBKEY out=$LOCAL_OUT"
[ "$DRY_RUN" = 1 ] && exit 0

# refuse before spending money, not before the dry-run plan
case ",$STAGES," in *,upload,*)
  [ -n "$HF_REPO" ] || die "upload stage needs --hf-repo"
  [ -n "${HF_TOKEN:-}" ] || die "upload stage needs HF_TOKEN" ;;
esac

# --- rent --------------------------------------------------------------------
rent_args=(instance rent --instance-type "$VTYPE" --image "$IMAGE" \
  --name "$NAME" --tag "$TAG" --with-public-ip --ssh-public-key "$PUBKEY")
for dc in ${DATACENTERS[@]+"${DATACENTERS[@]}"}; do
  rent_args+=(--datacenter "$dc")
done
rent_out=$("$RIFT" "${rent_args[@]}" 2>&1) || die "rent failed: $rent_out"
echo "$rent_out"
INSTANCE_ID=$(printf '%s\n' "$rent_out" | grep -oE '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}' | head -1)
[ -n "$INSTANCE_ID" ] || INSTANCE_ID=$(printf '%s\n' "$rent_out" | tail -1 | tr -d '[:space:]')
[ -n "$INSTANCE_ID" ] || die "could not parse instance id from rent output"
log "rented $INSTANCE_ID"

# detached watchdog: terminates the VM at the deadline even if this
# launcher dies before its EXIT trap runs
deadline=$(( ${SF_WATCHDOG_AFTER:-$((MAX_HOURS * 3600))} ))
(
  sleep "$deadline"
  "$RIFT" instance list --json 2>/dev/null | grep -q "$INSTANCE_ID" \
    && "$RIFT" instance terminate "$INSTANCE_ID" --yes
) >/dev/null 2>&1 &
WATCHDOG_PID=$!
disown "$WATCHDOG_PID" 2>/dev/null || true
log "watchdog armed: terminate $INSTANCE_ID in ${deadline}s"

# --- wait for ssh -------------------------------------------------------------
log "waiting for ssh"
up=0
for i in $(seq 1 "${SF_SSH_WAIT_MAX:-90}"); do
  "$RIFT" instance ssh "$INSTANCE_ID" -- true >/dev/null 2>&1 && { up=1; break; }
  sleep "${SF_SSH_WAIT_SLEEP:-10}"
done
[ "$up" = 1 ] || die "instance never accepted ssh -- terminating"

# --- push config + runner ------------------------------------------------------
ENV_FILE=$(mktemp)
{
  printf 'SF_MODEL=%q\n' "$MODEL"
  printf 'SF_REF=%q\n' "$REF"
  printf 'SF_STAGES=%q\n' "$STAGES"
  printf 'SF_RUN_NAME=%q\n' "$NAME"
  printf 'SF_HF_REPO=%q\n' "$HF_REPO"
  printf 'SF_VERIFY_MIN=%q\n' "${SF_VERIFY_MIN:-0.8}"
  [ -n "${HF_TOKEN:-}" ] && printf 'HF_TOKEN=%q\n' "$HF_TOKEN"
  [ -n "${SF_EXTRA_CMD:-}" ] && printf 'SF_EXTRA_CMD=%q\n' "$SF_EXTRA_CMD"
  [ -n "${SF_TRAIN_ARGS:-}" ] && printf 'SF_TRAIN_ARGS=%q\n' "$SF_TRAIN_ARGS"
  [ -n "${SF_RUN_DIR:-}" ] && printf 'SF_RUN_DIR=%q\n' "$SF_RUN_DIR"
  POOL=${SF_REPLAY_POOL:-}
  [ -n "${SF_REPLAY_SRC:-}" ] && \
    POOL="/root/replay-pool-in/$(basename "$SF_REPLAY_SRC")"
  [ -n "$POOL" ] && printf 'SF_REPLAY_POOL=%q\n' "$POOL"
  [ -n "${SF_REPLAY_FRAC:-}" ] && printf 'SF_REPLAY_FRAC=%q\n' "$SF_REPLAY_FRAC"
  :
} > "$ENV_FILE"
"$RIFT" instance ssh "$INSTANCE_ID" -- 'cat > /tmp/sf-env.sh' < "$ENV_FILE"
rm -f "$ENV_FILE"
log "vm_run.sh source: $VM_RUN_SRC sha256=$(sha256sum "$VM_RUN_FILE" | cut -c1-16)"
"$RIFT" instance ssh "$INSTANCE_ID" -- 'cat > /tmp/sf-run.sh && chmod +x /tmp/sf-run.sh' \
  < "$VM_RUN_FILE"
rm -f "$VM_RUN_FILE"

# Optional Gen-6+ anchor pool: upload the local replay pool before the run so
# the dataset stage's gen6_dataset path can read it.
if [ -n "$POOL_MEMBERS" ]; then
  log "uploading replay pool: $SF_REPLAY_SRC"
  printf '%s\n' "$POOL_MEMBERS" | tar czf - --no-recursion -C "$src_parent" -T - | \
    "$RIFT" instance ssh "$INSTANCE_ID" -- \
    'mkdir -p /root/replay-pool-in && tar xzf - -C /root/replay-pool-in'
fi

# --- run ------------------------------------------------------------------------
mkdir -p "$LOCAL_OUT"
rc=0
# shellcheck disable=SC2086
"$RIFT" instance ssh "$INSTANCE_ID" -- \
  "set -a; . /tmp/sf-env.sh; set +a; timeout ${deadline} bash /tmp/sf-run.sh" \
  2>&1 | tee "$LOCAL_OUT/$NAME.log" || rc=$?
log "pipeline exit $rc (log: $LOCAL_OUT/$NAME.log)"

# --- fetch artifacts -----------------------------------------------------------
fetch_dir=$LOCAL_OUT/$NAME
mkdir -p "$fetch_dir"
run_dir=${SF_RUN_DIR:-/root/gen5-run}
"$RIFT" instance ssh "$INSTANCE_ID" -- \
  "tar czf - --exclude='*/merged' --exclude='*/rl-merged' --exclude='*/checkpoint-*' \
   -C ${run_dir%/*} ${run_dir##*/} 2>/dev/null" > "$fetch_dir/artifacts.tgz" || true
"$RIFT" instance ssh "$INSTANCE_ID" -- \
  'tar czf - -C /root SelfForge-Toolkit/data 2>/dev/null' > "$fetch_dir/dataset.tgz" || true
log "artifacts -> $fetch_dir"
exit "$rc"
