# Offline stack upgrades

`scripts/offline_upgrade_pack.py` updates an installed stack that has no internet
access. One signed tar carries the new release. The script fetches it from a file
or a mirror on the local network, checks it, and switches the stack to it.

This is not the `BaseModelUpgradePack` of `selfforge/upgrade_pack.py`, which
carries evals and memory from one base model to the next and is not signed.

## Make a bundle

On the machine that makes releases:

```bash
python3 scripts/offline_upgrade_pack.py keygen release.key
python3 scripts/offline_upgrade_pack.py build --secret-key release.key \
  --version 2027.1 --sequence 7 \
  --component selfforge=dist/selfforge --component remnic=dist/remnic \
  --out stack-2027.1.tar
```

Each component is a directory of files that are ready to run. Links are refused
and empty directories are left out. `--sequence` must rise with every release.

A release of the whole stack has five components: `coreglass`, `darkhorse`,
`neuralsplice`, `remnic` and `selfforge`. Give `--full-stack` to `build`, `verify`
or `apply` and a bundle with one missing, or with any other, is refused.

Two files whose names differ only in case are refused, because some disks would
write them to one place. The message names both; `--exclude remnic/THEORY.MD`
leaves one out.

To pack the commit a checkout is at, copy it out first and turn its links into
files:

```bash
mkdir -p raw/remnic dist
git -C ../remnic archive HEAD | tar -x -C raw/remnic
cp -rL raw/remnic dist/remnic
```

That packs source only. Add build output and dependencies to `dist/remnic` if
the target needs them: it cannot download any. The manifest may be 16 MiB at
most, which is roughly 90,000 files.

Keep `release.key` off the target machines. Copy `release.key.pub` to them once,
by a route you trust, and not along with a bundle: whoever can replace both can
sign anything.

## Apply it

The target needs Python 3.11 and a checkout of this repository, and no packages.
It is tested on Linux only.

```bash
python3 scripts/offline_upgrade_pack.py apply /media/usb/stack-2027.1.tar \
  --public-key release.key.pub --into /opt/stack
```

The source can also be `http://10.0.0.5:8000/stack-2027.1.tar`, a mirror at a
loopback or private IP address. Host names, public and link-local addresses,
HTTPS, proxies and redirects are refused or not used. `verify` makes
the same checks on the bundle and installs nothing. It does not look at the
installed release, so only `apply` refuses an older one.

```text
/opt/stack/current -> releases/2027.1
/opt/stack/releases/2027.1/<component>/...
```

The Ed25519 signature is checked first, over the whole manifest. Every file must
then match its size and SHA-256 in that manifest, with none missing or added.
Only after that does `current` move, in one step. If anything fails before then,
`current` still points at the old release.

- **Older releases are refused.** The sequence must be above the installed one.
  To go back, apply the older bundle with `--allow-downgrade`.
- **Applying the installed bundle again** changes nothing if its files are
  intact, and installs a fresh copy if they are not.
- **Nothing is started, restarted or migrated.** Restart services yourself.
- **Old releases stay on disk.** Delete them when you no longer need them.

## Air gap

From a file, the script opens no connection. A test runs `apply` under
`tools/ci_airgap_smoke.py` and requires `outbound_cloud_calls` to be 0. That gate
also blocks loopback, so an `http://` source cannot be used under it.

CI checks this on every pull request and every day, in the job
`g16/offline-upgrade-egress`. It installs one `darkhorse` release, upgrades it to
the next from a local bundle under the gate, and fails on any outbound call. The
same upgrade with one call added must fail. The receipt is the run's
`offline-upgrade-egress` artifact. Darkhorse is private, so both releases are
stand-in files; `data/receipts/offline_upgrade_pack_five_component.json` records
an install of its real source.
