# Graft changed tensors into a cached GGUF, and check the cache before a retrain (WB #338)

A publisher replaces a few tensors of a large GGUF. Every machine that cached the old file would
download all of it again. The case this was written for is the MTP layer of Qwen4-35B-A3B, which
Qwen replaced on 2026-12-07: `blk.40.*` in one shard of every quant of
[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
`scripts/gguf_delta_graft.py` downloads those tensors alone, puts them into the cached file, and
tells a retrain whether the cache it is about to read is the new one.

For the trainer's default, `UD-Q4_K_XL`:

| | Bytes |
|---|---|
| both shards | 36,239,364,384 |
| shard 1, which holds `blk.40.*` | 24,719,106,144 |
| `blk.40.*`: 30 tensors, side by side | 593,886,208 |
| shard 2, the same file before and after | 11,520,258,240 |

The headers of the old and the new shard 1 are the same to the byte (compared by range request).
What has been run on real files, and what has not, is under [Tests](#tests).

## Commands

```bash
F=models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf

# is this cache from before the update? hashes every .gguf in it, no network
python3 scripts/gguf_delta_graft.py check --release models/UD-Q4_K_XL

# once: download the changed tensors as a patch, with its manifest (blk40.gguf.json)
python3 scripts/gguf_delta_graft.py fetch-patch --target $F --out blk40.gguf

# there and on every other machine that has the old file: no network
python3 scripts/gguf_delta_graft.py graft --target $F --patch blk40.gguf --dry-run
python3 scripts/gguf_delta_graft.py graft --target $F --patch blk40.gguf

# the trainer runs the check itself before it loads the model
python3 scripts/train_gguf_unsloth.py --model models ...
```

`make-patch --old OLD --new NEW --out PATCH` makes the same patch from two files on disk, for an
update that is not in a release table. `--tensors GLOB ...` chooses other tensors than `blk.40.*`.
It prints the SHA-256 of the new file. Compare it with the publisher's before the patch goes
anywhere: the manifest is what every later check trusts.

**In the Hugging Face hub cache**, graft with `--replace-symlink` and then give the trainer the
snapshot directory as `--model`. An online load by repository name asks the hub for the newest
revision and downloads the whole shard again: `hf_hub_download(dry_run=True)` of huggingface_hub
2.8.0 says `will_download=True` for a grafted file. An offline lookup (`local_files_only=True`)
returns the grafted one.

Exit status, all four: 0 done, or the cache may be used; 1 refused, with the reason and the target
unchanged; 2 bad input.

## What a patch is

A GGUF that holds the selected tensors of the new file, and a manifest under the key
`selfforge.graft.manifest` (also written beside it as JSON):

- the size and SHA-256 of the old file and of the new file;
- for each tensor its name, type, shape, size, offset, and the SHA-256 of its old and new bytes.

`make-patch` reads both files end to end and refuses unless the old file with those tensors
replaced is the new file to the byte. So it refuses when a tensor moved or changed type, shape or
size, when the header changed, and when a tensor outside the selection changed. It names what
differs. A selected tensor that did not change is carried anyway.

`fetch-patch` has only the old file. It takes the rest from a release table,
`configs/qwen4-35b-a3b-gguf-mtp-update.json`: the size and SHA-256 of each file at the revision
before the update and at the one after it, as the Hugging Face API lists them. In order:

1. The target must have the name of a file that the update changed, and its size.
2. The whole target must hash to the table's old file. Nothing is downloaded for a file that a patch
   cannot help.
3. The selected tensors are downloaded by byte range from the pinned revision. A dropped connection
   goes on where it stopped. A server that does not answer with exactly the range is refused.
4. The old file with the downloaded tensors must hash to the table's new file. This is where a
   damaged download, or an update that changed more than those tensors, is caught.
5. The patch is written, read back and hashed, and then gets its name.

The target is only read. No token is sent.

Unsloth publishes a script for the same update, `MTP/graft_mtp.py` in that repository. It writes
into the model file in place, so a crash during the write can leave a file that is neither version,
and in the hub cache it leaves the new bytes in a blob named by the old hash.

## What `graft` does, in order

Nothing before step 6 writes to the target or gives its name to another file.

1. The patch's tensors are hashed against its manifest.
2. The directory is locked (`flock`), so a second graft there is refused. The target's selected
   tensors are hashed. The new ones: nothing to do. The old ones: go on. Neither, or some of each:
   refused.
3. What a graft that was killed left behind is removed, also when the target is already the new
   file. Then free space for one more copy of the file is checked, and the target is given a
   second name and loses it again. Where it cannot have one, step 6 could not make its hard link,
   and the graft is refused here, before the long write.
4. A temporary file is written beside the target: the target's bytes, with the patch's bytes at the
   selected tensors' offsets. The bytes read must hash to the manifest's old file. This is where a
   file that differs from the old one outside `blk.40.*` is caught.
5. The temporary file is flushed to the disk (`F_FULLFSYNC` on macOS) and read back. It must hash
   to the manifest's new file.
6. A hard link to the old file is made beside it, the directory is flushed, the temporary file is
   renamed over the target, and the directory is flushed again.
7. The file at the target must be the one that was verified, with the new tensors. If not, the
   hard link is renamed back over the target.
8. The hard link is removed and `model.gguf.graft.json` records what was done. `--keep-backup`
   keeps the old file as `model.gguf.pre-graft`.

`--dry-run` does steps 1 to 4 without the temporary file. It reads the target once and hashes what
step 4 would read and what it would write, so it refuses a target that differs from the old file
outside `blk.40.*`, which the graft itself only finds after the write. It removes nothing, and it
does not try the second name of step 3, because that is a write.

A program that has the old file open or mapped keeps reading the old file, since the name is given
to a new file and the old one is never written to. Restart it to load the new one.

A graft that is killed leaves the target whole. If it died before the rename, the next graft
removes the temporary file and the second name it left. If it died after, the target is the new
file and the next graft says so, and says that `model.gguf.pre-graft` is still there.

A target that is a symbolic link is refused. The Hugging Face hub cache links each file to a blob
named by its SHA-256, and a graft through the link would leave the new bytes under the old hash.
`--replace-symlink` puts the grafted file in the link's place and leaves the blob alone; the blob
then still takes its 36 GB until the cache is pruned.

If the old file cannot be renamed back in step 7, the command says `NOT ROLLED BACK` and where the
old file is. It is not removed. If the hard link cannot be removed in step 8, the graft is done:
the command says so, exits 0, and names the link in the receipt as a kept backup.

## What `check` proves

| Evidence | Says | Is it proof |
|---|---|---|
| `--release`: the whole file hashes to a published one, changed or not | PASS | yes |
| `--release`: it hashes to one from before the update | STALE | yes |
| `--release`: neither | UNKNOWN | the file is something else, or damaged |
| `--manifest`: the file's selected tensors hash to the new ones | PASS | yes, for those tensors; `--full` hashes the whole file against the published one |
| `--manifest`: they hash to the old ones | STALE | yes |
| `--manifest`: neither | UNKNOWN | the file is something else |
| no manifest, or a file it does not describe: last written before `--cutoff` | STALE | that it was not published later, yes; that the update changed it, no |
| the same, last written after `--cutoff` | UNVERIFIED | no: a copy of an old file is new on disk |
| a link whose file is gone, such as a pruned blob of the hub cache | MISSING | yes: there is nothing to read |
| `-00001-of-00002.gguf` found in a directory without `-00002-of-00002.gguf` | MISSING | yes: the names say how many shards there are |

`--cutoff` is 2026-12-07 00:00 UTC unless given. `--date-only` accepts UNVERIFIED as a pass; it is
there for files no manifest covers, such as `--glob '*.safetensors'`. A link is dated by the file
it names. `--repo ORG/NAME` searches that model in the hub cache. A cache with no model file in it
is bad input, not a pass.

Use `--release` for the Qwen4 cache. A manifest describes one file, so with `--manifest` the shard
that the update did not change is judged by its date, and a correct cache reads as STALE.

`scripts/train_gguf_unsloth.py` runs the `--release` check on the shards it is about to load, before
it imports Unsloth, and stops with exit status 1 on STALE or UNKNOWN. It reads every shard once:
36 GB for `UD-Q4_K_XL`. It looks in `--model` when that is a directory, else in the hub cache at the
revision `refs/main` names. When nothing is cached there is nothing to check, and the load downloads
the published files. A GGUF whose name is not in the table is not checked, and the log says so.
`--skip-cache-check` turns the check off.

## Limits

- **Same layout only.** A re-quantized tensor, a new tensor, or a changed chat template in the
  header cannot be grafted. `make-patch` says which it is; `fetch-patch` can only say that the
  result is not the published file.
- **The release table is fixed.** It holds the 51 `.gguf` files that are in the repository both at
  `85a5118` and at `400b911`. A later update needs a new table (`--release-file`), and until then
  its files read as UNKNOWN.
- **Disk.** The temporary file is as large as the model. Extents are not shared with the old file
  on file systems that could share them.
- **Time.** The model is read twice and written once, and a dry run reads it once. On the
  container this was written on, a 680 MiB synthetic file took 3.3 s end to end; a 36 GB file was
  not timed.
- **One file at a time.** For a split model, make and apply a patch for each shard that changed.
- **What `check` looks at.** Every matching file under a directory, through links to directories too.
  A directory that cannot be read fails the check, and so does a split model without all its shards.
  A GGUF is told by its name or by its first four bytes: a blob of the hub cache (named by its hash),
  `MODEL.GGUF` and the `.pre-graft` file of `--keep-backup` are read like `model.gguf`, so
  `--manifest` settles them and `--date-only` does not pass an old one. `--full` needs `--manifest`
  or `--release`; without a published hash to compare with it is bad input (exit 2).
- **A manifest must change something.** One whose new tensors are its old ones, or whose result is
  its base, is bad input: `check` would call the file from before the update the new one.
- **The manifest beside the patch.** `make-patch` and `fetch-patch` write `OUT.json` as well as
  `OUT`, and refuse when either name is a file the patch is made from.
  A model of which nothing is in the cache is not noticed. A shard given by its own path is judged
  alone.
- **The rollback link is a hard link.** A file system without them (exFAT) cannot be grafted on.
  Nor can a file that belongs to another user and that this one may read but not write, where Linux
  has `fs.protected_hardlinks` on, as most distributions do. Both are refused at step 3, with
  nothing written. A dry run does not notice either.
- **The hub cache.** With `--replace-symlink` the file at that snapshot path is right. The graft
  does not tell the `huggingface_hub` library anything: no blob is stored under the new hash and
  the snapshot keeps its old revision, so an online load downloads the new one (see Commands).
- **Owner.** The new file has the old one's permission bits and belongs to whoever ran the graft.
- **Linux and macOS.** The lock is `flock` on the directory. Network file systems where `flock`
  or `rename` do not behave as local ones do were not tried.
- **Power loss is tested on a model of a disk, not on a disk.** Before and after every flush, link,
  rename and removal, the tests cut the power and try every state the directory can then be in: what
  was flushed stays, any selection of the later changes of names is kept, and a file that was not
  flushed is empty, cut short, partly zeros, or whole. In each state the target is the whole old or
  the whole new file, the old file is still there until the new one has been checked, and the next
  graft finishes. A disk that reports a flush it did not do is outside that model.

## Tests

`tests/test_gguf_delta_graft.py` works on synthetic GGUF files of about 40 KB, in float32, float16
and Q8_0, with reads cut to 4 KiB so every tensor crosses many of them. The hub is a loopback
server. No model is downloaded.

```bash
python3 -m pytest tests/test_gguf_delta_graft.py tests/test_train_gguf_unsloth.py -q
```

They cover: tensor offsets against a second reader written with `struct`; a grafted file equal to
the published one byte for byte; each refusal with the target unchanged and nothing left beside
it; a failure at the flush, the rename, the rollback link and after the swap; a real process
killed at the rename; a fetched patch equal to the one made from both files, for no more bytes than
its tensors and their padding; dropped, refused, wrong and damaged downloads; and the rows of the
table above. They also cover a retry after a killed graft, a second graft that gets the lock late, a
backup that cannot be removed, and what `check` does with missing files and unreadable manifests.
A dry run is held to the graft's own refusals, and a target that can have no second name is
refused with no temporary file written.

On real files, by hand on 2026-12-23: `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2,006,805,984 bytes) from
before the update was STALE, `fetch-patch` downloaded its 30 `blk.40.*` tensors (915,168,256 bytes),
`graft` applied them, and the file then had the published SHA-256 (`09ee7bbe…`). `UD-Q4_K_XL` itself
was not downloaded or grafted; only its headers were read.
