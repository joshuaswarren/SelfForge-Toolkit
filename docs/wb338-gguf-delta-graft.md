# Graft changed tensors into a cached GGUF, and check the cache before a retrain (WB #338)

A publisher replaces a few tensors of a large GGUF. Every machine that cached the old file would
download all of it again. The case this was written for is `blk.40.*` of a 36 GB Qwen4 file:
594 MB of tensors. `scripts/gguf_delta_graft.py` makes a patch of those tensors on the one machine
that has both files, applies it everywhere else, and tells a retrain whether the cache it is about
to read is the new one.

Neither of those two files has been through this code. Everything below was run on synthetic GGUF
files written by the tests.

## Commands

```bash
# once, where the old and the new file both are: a patch and its manifest (blk40.gguf.json)
python3 scripts/gguf_delta_graft.py make-patch --old cache/model.gguf --new fresh/model.gguf --out blk40.gguf

# everywhere else
python3 scripts/gguf_delta_graft.py graft --target cache/model.gguf --patch blk40.gguf --dry-run
python3 scripts/gguf_delta_graft.py graft --target cache/model.gguf --patch blk40.gguf

# before a retrain: stop unless every cached file is the new one
python3 scripts/gguf_delta_graft.py check cache/ --manifest blk40.gguf.json \
    && python3 scripts/train_gguf_unsloth.py ...
```

`--tensors GLOB ...` chooses other tensors than `blk.40.*`. `make-patch` prints the SHA-256 of the
new file. Compare it with the publisher's before the patch goes anywhere: the manifest is what
every later check trusts.

Exit status, all three: 0 done, or the cache may be used; 1 refused, with the reason and the target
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

## What `graft` does, in order

Nothing before step 6 touches the target.

1. The patch's tensors are hashed against its manifest.
2. The directory is locked (`flock`), so a second graft there is refused. The target's selected
   tensors are hashed. The new ones: nothing to do. The old ones: go on. Neither, or some of each:
   refused.
3. What a graft that was killed left behind is removed. Then free space for one more copy of the
   file is checked.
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
| `--manifest`: the file's selected tensors hash to the new ones | PASS | yes, for those tensors; `--full` hashes the whole file against the published one |
| `--manifest`: they hash to the old ones | STALE | yes |
| `--manifest`: neither | UNKNOWN | the file is something else |
| no manifest, or a file it does not describe: last written before `--cutoff` | STALE | yes: it cannot be a file published later |
| the same, last written after `--cutoff` | UNVERIFIED | no: a copy of an old file is new on disk |
| a link whose file is gone, such as a pruned blob of the hub cache | MISSING | yes: there is nothing to read |

`--cutoff` is 2026-12-07 00:00 UTC unless given. `--date-only` accepts UNVERIFIED as a pass; it is
there for files no manifest covers, such as `--glob '*.safetensors'`. A link is dated by the file
it names. `--repo ORG/NAME` searches that model in the hub cache. A cache with no model file in it
is bad input, not a pass.

The check is a command to run before the trainer. No trainer here calls it.

## Limits

- **Same layout only.** A re-quantized tensor, a new tensor, or a changed chat template in the
  header cannot be grafted. `make-patch` says which it is.
- **Disk.** The temporary file is as large as the model. Extents are not shared with the old file
  on file systems that could share them.
- **Time.** The model is read twice and written once. On the container this was written on, a
  680 MiB synthetic file took 3.3 s end to end; a 36 GB file was not timed.
- **One file at a time.** For a split model, make and apply a patch for each shard that changed.
- **What `check` looks at.** Every matching file under a directory, through links to directories too.
  A directory that cannot be read fails the check. A shard that has no name in the cache at all is
  not noticed.
- **The rollback link is a hard link.** On a file system without them (exFAT) the graft stops
  before the rename and the target is unchanged.
- **The hub cache.** With `--replace-symlink` the file at that snapshot path is right. The graft
  does not tell the `huggingface_hub` library anything: no blob is stored under the new hash and
  the snapshot keeps its old revision. Whether a later online load then reuses the grafted file
  or downloads the new revision was not tried. Load the grafted file by its path.
- **Owner.** The new file has the old one's permission bits and belongs to whoever ran the graft.
- **Linux and macOS.** The lock is `flock` on the directory. Network file systems where `flock`
  or `rename` do not behave as local ones do were not tried.
- **Power loss was not tested.** The order of flushes is tested, and a process killed with SIGKILL
  at the rename is tested. What a given disk does with a flush is not.

## Tests

`tests/test_gguf_delta_graft.py`: 57 tests on synthetic GGUF files of about 40 KB, in float32,
float16 and Q8_0, with reads cut to 4 KiB so every tensor crosses many of them. No model is
downloaded.

```bash
python3 -m pytest tests/test_gguf_delta_graft.py -q
```

Eleven more cover a retry after a killed graft, a second graft that gets the lock late, a backup
that cannot be removed, and what `check` does with missing files and unreadable manifests.

They cover: tensor offsets against a second reader written with `struct`; a grafted file equal to
the published one byte for byte; each refusal with the target unchanged and nothing left beside
it; a failure at the flush, the rename, the rollback link and after the swap; a real process
killed at the rename; and every row of the table above.
