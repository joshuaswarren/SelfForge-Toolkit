"""Tests for scripts/applesilicon_specialist_corpus.py and specialist config."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import applesilicon_specialist_corpus as asc
import sft_overfit_guard as guard

ROOT = Path(__file__).parent.parent
PAIRS = ROOT / "data" / "applesilicon_m5m6_specialist_pairs.jsonl"
CONFIG = ROOT / "configs" / "selfforge-35b-gen6-m5m6-specialist-lora.yaml"


def test_curated_pairs_file_valid():
    pairs = asc.load_pairs(PAIRS)
    assert len(pairs) >= 20
    topics = {p["topic"] for p in pairs}
    assert "h18-dual-ane" in topics
    assert "mesa-agx3-spill-cliff" in topics or "m6-g18g-vulkan" in topics
    assert "coreglass-spill-cliff" in topics or "coreglass" in topics
    assert "m5-g17c-agx" in topics


def test_validate_pairs_quality_report():
    report = asc.validate_pairs_quality(asc.load_pairs(PAIRS))
    assert report["unique_fingerprints"] == report["pair_count"]


def test_pair_to_messages_has_assistant():
    pairs = asc.load_pairs(PAIRS)
    msgs = asc.pair_to_messages(pairs[0])
    roles = [m["role"] for m in msgs]
    assert "user" in roles and "assistant" in roles


def test_distill_raw_commit():
    raw = {"kind": "commit", "repo": "omarchy-mlx", "title": "m5 sdpa",
           "text": "calibrate G17C caps"}
    d = asc.distill_raw_row(raw)
    assert d and d["distilled"] and "omarchy-mlx" in d["tags"]


def _replay_fixture(tmp_path: Path, n: int) -> Path:
    p = tmp_path / "replay.jsonl"
    lines = []
    for i in range(n):
        row = {"messages": [
            {"role": "user", "content": f"general coding {i}"},
            {"role": "assistant", "content": f"ok {i}"},
        ]}
        lines.append(json.dumps(row))
    p.write_text("\n".join(lines) + "\n")
    return p


def test_build_with_replay_passes_guard(tmp_path):
    replay = _replay_fixture(tmp_path, 12)
    out = tmp_path / "corpus"
    report = asc.build(
        pairs_path=PAIRS, out=out, replay_path=replay,
        min_replay_frac=0.30, seed=42, strict_replay=True)
    assert report["ok"] is True
    assert report["replay_frac"] >= 0.30
    assert (out / "train.jsonl").is_file()
    verdict = guard.check_corpus(out, 0.30, 0.05, strict=True)
    assert verdict["ok"]


def test_build_refuses_without_replay(tmp_path):
    out = tmp_path / "corpus"
    with pytest.raises(SystemExit):
        asc.build(pairs_path=PAIRS, out=out, strict_replay=True)


def test_specialist_config_keys():
    cfg = asc.load_yaml_config(CONFIG)
    assert cfg["base_model"] == "joshuaswarren/SelfForge-35B-Gen6-Stage1"
    assert cfg["lora_r"] == 32
    assert cfg["min_replay_frac"] == 0.30


def test_cli_smoke(tmp_path):
    replay = _replay_fixture(tmp_path, 12)
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "applesilicon_specialist_corpus.py"),
         "--replay", str(replay), "--out", str(out), "--seed", "9"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert (out / "report.json").is_file()


def test_train_replay_floor_all_seeds(tmp_path):
    """Replay mixed into train only after domain train/valid split (w71 #45)."""
    replay = _replay_fixture(tmp_path, 40)
    failures = []
    for seed in range(60):
        out = tmp_path / f"corpus-{seed}"
        report = asc.build(
            pairs_path=PAIRS, out=out, replay_path=replay,
            min_replay_frac=0.30, seed=seed, strict_replay=True)
        train = [
            json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()
            if line.strip()
        ]
        rf = sum(1 for row in train if row.get("replay")) / len(train)
        verdict = guard.check_corpus(out, 0.30, 0.05, strict=True)
        if (
            rf < 0.30 - 1e-9
            or not report["ok"]
            or not verdict["ok"]
            or verdict["replay_frac"] < 0.30 - 1e-9
        ):
            failures.append((
                seed, round(rf, 4), report["ok"], verdict["replay_frac"]))
    assert not failures, f"replay floor miss: {failures[:5]}"


def test_replay_rows_needed_for_guard_scan():
    """Sizer matches check_corpus rglob (2x train + valid, no replay on valid)."""
    n_d, n_v, f = 17, 1, 0.30
    r = asc.replay_rows_needed_for_guard(n_d, n_v, f)
    total = 2 * (n_d + r) + n_v
    assert 2 * r / total >= f - 1e-9

def test_system_message_omits_sources_paths():
    pairs = asc.load_pairs(PAIRS)
    p = next(x for x in pairs if x.get("sources"))
    msgs = asc.pair_to_messages(p)
    sys = next((m for m in msgs if m.get("role") == "system"), None)
    assert sys is not None
    assert "Sources:" not in sys["content"]


def test_pairs_contain_no_private_fleet_metadata():
    blob = PAIRS.read_text().lower()
    forbidden = (
        "omarchy-mplus-private",
        "w8g-",
        "w7c",
        "99790df2",
        "docs/lab-macs",
        "h18-dual-ane-boot",
        "m5-boot-authority",
        "/receipts/",
    )
    for needle in forbidden:
        assert needle not in blob, needle
