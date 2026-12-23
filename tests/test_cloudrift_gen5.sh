#!/usr/bin/env bash
# Gate for the CloudRift Gen-5 launcher (cloudrift_gen5.sh +
# cloudrift_vm_run.sh). Host-runnable: a stub `rift` on PATH records its
# calls; no cloud, no GPU, no billing. Proves the terminate trap fires on
# every failure path -- the zero-zombie-billing guarantee.
set -u
cd "$(dirname "$0")/.." || exit 1
fails=0
check() {
    if [ "$2" -eq 0 ]; then echo "ok: $1"; else echo "FAIL: $1"; fails=$((fails + 1)); fi
}

# 1. both scripts parse
bash -n scripts/cloudrift_gen5.sh
check "cloudrift_gen5.sh parses" $?
bash -n scripts/cloudrift_vm_run.sh
check "cloudrift_vm_run.sh parses" $?

# --- stub rift ---------------------------------------------------------------
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin" "$T/ssh-pub"
echo fake > "$T/ssh-pub/id_ed25519.pub"
cat > "$T/bin/rift" <<'STUB'
#!/usr/bin/env bash
echo "$@" >> "$RIFT_CALLS"
case "$1 $2" in
  "instance-type list")
    echo 'VARIANT        GPUS  PRICE'
    echo 'generic-cpu.1  0     0.10'
    echo 'rtx-pro-6000.1 1     1.20'
    echo 'h100.2x        2     4.00'
    ;;
  "instance rent")
    echo '3fa85f64-5717-4562-b3fc-2c963f66afa6'
    echo rented > "$RIFT_STATE"
    ;;
  "instance list")
    if [ -f "$RIFT_STATE" ]; then
      echo '[{"id":"3fa85f64-5717-4562-b3fc-2c963f66afa6","tags":["selfforge-gen5"]}]'
    else
      echo '[]'
    fi
    ;;
  "instance ssh")
    # consume any stdin push; capture the env-file push for assertions
    case "$*" in
      *"cat > /tmp/sf-env.sh"*)          cat > "$RIFT_STATE.env" ;;
      *"mkdir -p /root/replay-pool-in"*) cat > "$RIFT_STATE.tgz" ;;
      *)                                 cat >/dev/null 2>&1 || true ;;
    esac
    case "${STUB_SSH_MODE:-ok}" in
      hang) sleep 60 ;;
      fail) exit 1 ;;
      *)    exit 0 ;;
    esac
    ;;
  "instance terminate") rm -f "$RIFT_STATE"; echo terminated ;;
esac
exit 0
STUB
chmod +x "$T/bin/rift"
cp "$T/bin/rift" "$T/bin/rift.full"  # test 9 swaps in a mini-stub; restore for later tests

run() {
  RIFT_CALLS="$T/calls" RIFT_STATE="$T/state" PATH="$T/bin:$PATH" \
    SF_SSH_PUBKEY="$T/ssh-pub/id_ed25519.pub" \
    SF_WATCHDOG_AFTER=${SF_WATCHDOG_AFTER:-900} SF_SSH_WAIT_MAX=3 \
    SF_SSH_WAIT_SLEEP=0 \
    bash scripts/cloudrift_gen5.sh "$@"
}

# 2. --help exits 0
run --help >/dev/null 2>&1
check "--help exits 0" $?

# 3. missing image refused with 44
run --image '' --dry-run >/dev/null 2>&1
[ $? -eq 44 ]
check "missing --image refused with 44" $?

# 4. dry-run picks the 2x h100 variant and rents nothing
: > "$T/calls"
out=$(run --image img://cuda --dry-run 2>&1)
echo "$out" | grep -q 'type=h100.2x'
check "auto pick prefers 2x-h100 variant" $?
grep -q 'instance rent' "$T/calls" && rc=1 || rc=0
check "dry-run never rents" $rc

# 5. missing credentials for upload refused with 44 before any rent
: > "$T/calls"
run --image img://cuda --hf-repo joshuaswarren/sf-gen5 >/dev/null 2>&1
[ $? -eq 44 ]
check "upload without HF_TOKEN refused with 44" $?
grep -q 'instance rent' "$T/calls" && rc=1 || rc=0
check "refusal happened before rent" $rc

# 6. mid-run failure still terminates the instance (the billing guard)
: > "$T/calls"
STUB_SSH_MODE=fail run --image img://cuda --stages dataset >/dev/null 2>&1
grep -q 'instance terminate 3fa85f64-5717-4562-b3fc-2c963f66afa6' "$T/calls"
check "ssh failure -> instance terminate fired" $?

# 7. clean run: rent -> ssh -> terminate in order
: > "$T/calls"
run --image img://cuda --stages dataset --out "$T/out" >/dev/null 2>&1
check "clean run exits 0" $?
awk '{print NR, $0}' "$T/calls" | grep -q 'rent' && \
  grep -n 'instance terminate' "$T/calls" >/dev/null
check "rent and terminate both called" $?

# 8. watchdog kills a hung run after SF_WATCHDOG_AFTER seconds
: > "$T/calls"
STUB_SSH_MODE=hang SF_WATCHDOG_AFTER=2 run --image img://cuda \
  --stages dataset >/dev/null 2>&1 &
wpid=$!
sleep 8
grep -q 'instance terminate 3fa85f64' "$T/calls"
check "watchdog terminates hung instance" $?
kill -9 $wpid 2>/dev/null; wait $wpid 2>/dev/null

# 9. --sweep terminates tagged instances
cat > "$T/bin/rift" <<'STUB'
#!/usr/bin/env bash
echo "$@" >> "$RIFT_CALLS"
if [ "$1 $2" = "instance list" ]; then
  echo '[{"id":"deadbeef-0000-0000-0000-000000000001","tags":["selfforge-gen5"]},{"id":"cafe0000-0000-0000-0000-000000000002","tags":["other"]}]'
fi
exit 0
STUB
chmod +x "$T/bin/rift"
: > "$T/calls"
run --sweep >/dev/null 2>&1
grep -q 'terminate deadbeef' "$T/calls" && ! grep -q 'terminate cafe' "$T/calls"
check "sweep kills only tagged zombies" $?

# 10. vm runner refuses when SF_MODEL unset (env contract enforced)
SF_MODEL= bash scripts/cloudrift_vm_run.sh >/dev/null 2>&1
[ $? -ne 0 ]
check "vm_run refuses without SF_MODEL" $?

# 11. RL stage is wired: default stages include rl, auto-detect looks for
# scripts/gen5_rl.{sh,py}, and eval prefers the g5/rl-merged product dir
grep -q 'SF_STAGES:-dataset,train,rl,eval,upload' scripts/cloudrift_vm_run.sh \
  && grep -q 'gen5_rl\.sh' scripts/cloudrift_vm_run.sh \
  && grep -q 'gen5_rl\.py' scripts/cloudrift_vm_run.sh
check "rl stage default-on with auto-detect" $?
grep -q 'rl-merged' scripts/cloudrift_vm_run.sh
check "eval serves rl-merged product when present" $?

# 12. RL detection logic: gen5_rl.sh wins over gen5_rl.py; SF_EXTRA_CMD wins
# over both. Exercise the real block, extracted verbatim.
sed -n '/^RL_CMD=/,/^fi$/p' scripts/cloudrift_vm_run.sh > "$T/det.sh"
mkdir -p "$T/repo/scripts" && cd "$T/repo"
touch scripts/gen5_rl.sh scripts/gen5_rl.py
( VENV=/v . "$T/det.sh"; echo "RL_CMD=$RL_CMD" ) > "$T/det1" 2>&1
grep -q 'bash scripts/gen5_rl.sh' "$T/det1"
check "auto-detect picks gen5_rl.sh" $?
( VENV=/v SF_EXTRA_CMD='echo hi' . "$T/det.sh"; echo "RL_CMD=$RL_CMD" ) > "$T/det2" 2>&1
grep -q 'RL_CMD=echo hi' "$T/det2"
check "SF_EXTRA_CMD overrides auto-detect" $?
cd - >/dev/null

# 13. SF_REPLAY_SRC uploads the pool + forwards SF_REPLAY_POOL, so the vm
# dataset stage takes the gen6 anchor path (the Gen-5 forgetting fix)
cp "$T/bin/rift.full" "$T/bin/rift"
mkdir -p "$T/pooldir" && echo '{"messages":[]}' > "$T/pooldir/pool.jsonl"
: > "$T/calls"; rm -f "$T/state.env"
SF_REPLAY_SRC="$T/pooldir/pool.jsonl" run --image img://cuda --stages dataset \
  --out "$T/out2" >/dev/null 2>&1
check "replay-src run exits 0" $?
grep -q 'SF_REPLAY_POOL=/root/replay-pool-in/pool.jsonl' "$T/state.env"
check "SF_REPLAY_POOL forwarded to vm env" $?
grep -q 'replay-pool-in' "$T/calls"
check "replay pool upload ran" $?
grep -q 'gen6_dataset.py' scripts/cloudrift_vm_run.sh \
  && grep -q 'SF_REPLAY_FRAC:-0.30' scripts/cloudrift_vm_run.sh
check "vm dataset stage has gen6 anchor path" $?

# 14. no SF_REPLAY_* -> legacy gen5 path, no pool in the vm env
: > "$T/calls"; rm -f "$T/state.env"
run --image img://cuda --stages dataset --out "$T/out3" >/dev/null 2>&1
check "no-replay run exits 0" $?
grep -q 'SF_REPLAY_POOL' "$T/state.env" 2>/dev/null && rc=1 || rc=0
check "no pool forwarded without SF_REPLAY_*" $?

# 15. anchor floor: SF_REPLAY_FRAC below 0.30 refused before rent (wBG bug 1)
: > "$T/calls"
SF_REPLAY_SRC="$T/pooldir/pool.jsonl" SF_REPLAY_FRAC=0.10 run --image img://cuda \
  --stages dataset --out "$T/out4" >/dev/null 2>&1 && rc=0 || rc=$?
{ [ "$rc" -eq 44 ] && ! grep -q 'instance rent' "$T/calls"; }
check "SF_REPLAY_FRAC<0.30 refused before rent" $?
SF_REPLAY_SRC="$T/pooldir/pool.jsonl" SF_REPLAY_FRAC=bogus run --image img://cuda \
  --stages dataset --out "$T/out4b" >/dev/null 2>&1 && rc=0 || rc=$?
{ [ "$rc" -eq 44 ] && ! grep -q 'instance rent' "$T/calls"; }
check "non-numeric SF_REPLAY_FRAC refused before rent" $?

# 16. dir SRC ships only regular *.jsonl (wBG security bug 2)
mkdir -p "$T/pooldir2"
echo '{"messages":[]}' > "$T/pooldir2/rows.jsonl"
echo junk > "$T/pooldir2/unrelated.txt"
ln -s "$T/pooldir/pool.jsonl" "$T/pooldir2/link.jsonl"
: > "$T/calls"; rm -f "$T/state.tgz"
SF_REPLAY_SRC="$T/pooldir2" run --image img://cuda --stages dataset \
  --out "$T/out5" >/dev/null 2>&1
check "dir replay-src run exits 0" $?
tar tzf "$T/state.tgz" | grep -q unrelated && rc=1 || rc=0
check "non-jsonl/symlink members not uploaded" $?
tar tzf "$T/state.tgz" | grep -q 'pooldir2/rows.jsonl'
check "jsonl rows uploaded under dirname" $?

# 17. symlink + empty + non-jsonl SRC all refused before rent (wBG bug 3)
ln -sf "$T/pooldir/pool.jsonl" "$T/link.jsonl"
: > "$T/calls"
SF_REPLAY_SRC="$T/link.jsonl" run --image img://cuda --stages dataset \
  --out "$T/out6" >/dev/null 2>&1 && rc=0 || rc=$?
{ [ "$rc" -eq 44 ] && ! grep -q 'instance rent' "$T/calls"; }
check "symlink replay-src refused before rent" $?
: > "$T/calls"; : > "$T/empty.jsonl"
SF_REPLAY_SRC="$T/empty.jsonl" run --image img://cuda --stages dataset \
  --out "$T/out7" >/dev/null 2>&1 && rc=0 || rc=$?
{ [ "$rc" -eq 44 ] && ! grep -q 'instance rent' "$T/calls"; }
check "empty replay-src refused before rent" $?
: > "$T/calls"; echo x > "$T/notpool.txt"
SF_REPLAY_SRC="$T/notpool.txt" run --image img://cuda --stages dataset \
  --out "$T/out8" >/dev/null 2>&1 && rc=0 || rc=$?
[ "$rc" -eq 44 ]
check "non-jsonl replay-src refused" $?
mkdir -p "$T/nopool" && echo x > "$T/nopool/x.txt"
: > "$T/calls"
SF_REPLAY_SRC="$T/nopool" run --image img://cuda --stages dataset \
  --out "$T/out9" >/dev/null 2>&1 && rc=0 || rc=$?
{ [ "$rc" -eq 44 ] && ! grep -q 'instance rent' "$T/calls"; }
check "dir without jsonl refused before rent" $?

# 18. boundary: symlinked dir via trailing slash + all-empty dir refused (wBG r2)
mkdir -p "$T/poolreal" && echo '{"messages":[]}' > "$T/poolreal/rows.jsonl"
ln -s "$T/poolreal" "$T/pointer"
: > "$T/calls"
SF_REPLAY_SRC="$T/pointer/" run --image img://cuda --stages dataset \
  --out "$T/out10" >/dev/null 2>&1 && rc=0 || rc=$?
{ [ "$rc" -eq 44 ] && ! grep -q 'instance rent' "$T/calls"; }
check "trailing-slash symlinked dir refused before rent" $?
mkdir -p "$T/allempty" && : > "$T/allempty/empty.jsonl"
: > "$T/calls"
SF_REPLAY_SRC="$T/allempty" run --image img://cuda --stages dataset \
  --out "$T/out11" >/dev/null 2>&1 && rc=0 || rc=$?
{ [ "$rc" -eq 44 ] && ! grep -q 'instance rent' "$T/calls"; }
check "all-empty jsonl dir refused before rent" $?

# 19. vm gate points at the actual CUDA train file, not the dir (wBG r2)
grep -q 'check-corpus \\$' scripts/cloudrift_vm_run.sh \
  && grep -q 'data/corpus/train.jsonl' scripts/cloudrift_vm_run.sh
check "corpus gate checks train.jsonl not dir" $?

if [ "$fails" -gt 0 ]; then echo "$fails FAILURES"; exit 1; fi
echo "all checks passed"
