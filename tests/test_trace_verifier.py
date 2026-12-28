"""Local trace verifier: RSI and Remnic traces verify when valid, and a mutated trace never does.

Run: python3 -m pytest tests/test_trace_verifier.py
"""
from __future__ import annotations

import hashlib
import json
import random
import string
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import clean_trace_loader as loader  # noqa: E402
import trace_verifier as tv  # noqa: E402
from selfforge import upgrade_pack as up  # noqa: E402


def words(seed, n=30):
    rng = random.Random(seed)
    return " ".join("".join(rng.choices(string.ascii_lowercase, k=6)) for _ in range(n))


def rsi(**changes):
    return {"trace_id": "r-1", "task_id": "r-1", "prompt": words(3), "source": "def forward(x):\n    return x\n",
            "proposer_model": "M", "verdict": "pass", "meta": {"finish_reason": "stop"}, **changes}


def export(root: Path, records: dict[str, str]) -> Path:
    """A Remnic `export --format json` directory whose manifest lists every record."""
    root.mkdir(parents=True, exist_ok=True)
    files = [{"path": p, "sha256": hashlib.sha256(t.encode()).hexdigest(), "bytes": len(t.encode())}
             for p, t in records.items()]
    manifest = {"format": "openclaw-engram-export", "schemaVersion": 1, "files": files}
    (root / "manifest.json").write_text(json.dumps(manifest))
    bundle = {"manifest": manifest, "records": [{"path": p, "content": t} for p, t in records.items()]}
    (root / "bundle.json").write_text(json.dumps(bundle))
    return root


def jsonl(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def codes(findings):
    return sorted(finding["code"] for finding in findings)


# ---- RSI rows: valid traces accept ----------------------------------------------------


def test_a_valid_pass_row_has_no_findings():
    assert tv.rsi_findings(rsi(), "r:1") == []


def test_top_level_finish_reason_counts_as_recorded():
    assert tv.rsi_findings({"prompt": "p", "source": "s", "verdict": "pass",
                            "finish_reason": "stop"}, "r:1") == []
    assert tv.rsi_findings({"prompt": "p", "source": "s", "verdict": "pass",
                            "finish_reason": "stop", "meta": {"finish_reason": "length"}},
                           "r:1") == []
    assert tv.rsi_findings(rsi(meta={"finish_reason": "stop"}), "r:1") == []


def test_a_fail_row_may_record_any_finish_reason():
    assert tv.rsi_findings(rsi(verdict="fail", meta={"finish_reason": "length"}), "r:1") == []
    assert tv.rsi_findings(rsi(verdict="fail", meta={}), "r:1") == []


def test_an_unverified_row_without_verdict_passes_shape():
    row = rsi()
    del row["verdict"], row["meta"]
    assert tv.rsi_findings(row, "r:1") == []


def test_the_verifier_agrees_with_upgrade_pack_on_a_valid_export(tmp_path):
    records = {"facts/a.md": words(1), "procedures/b.md": words(2)}
    root = export(tmp_path / "memory", records)
    verified, findings = tv.verify_remnic_export(root)
    assert sorted(record["path"] for record in verified) == sorted(records)
    assert len(verified) == 2 and findings == []
    up._parse_remnic((root / "manifest.json").read_bytes(),
                     (root / "bundle.json").read_bytes(), f"{root}/")


# ---- RSI rows: mutated traces reject --------------------------------------------------


@pytest.mark.parametrize("changes, code", [
    ({"prompt": ""}, "empty_prompt"),
    ({"source": ""}, "empty_source"),
    ({"prompt": None}, "prompt_type"),
    ({"source": ["def x()"]}, "source_type"),
    ({"verdict": "PASS"}, "verdict_value"),
    ({"verdict": "aborted"}, "verdict_value"),
    ({"proposer_model": ""}, "proposer_model_type"),
    ({"meta": ["not", "a", "mapping"]}, None),
    ({"meta": {"finish_reason": "length"}}, "truncated_pass"),
    ({"meta": {}}, "truncated_pass"),
    ({"meta": {"finish_reason": None}}, "truncated_pass"),
])
def test_a_mutated_rsi_row_is_rejected(changes, code):
    findings = tv.rsi_findings(rsi(**changes), "r:1")
    assert codes(findings) == ([code] if code else ["meta_type", "truncated_pass"])
    if code:
        assert len(findings) == 1


def test_a_broken_meta_is_reported_next_to_the_finish_reason_it_hides():
    findings = tv.rsi_findings(rsi(meta=["not", "a", "mapping"]), "r:1")
    assert codes(findings) == ["meta_type", "truncated_pass"]


def test_a_wiped_source_is_a_mutation_not_an_empty_answer():
    findings = tv.rsi_findings(rsi(source="   "), "r:1")
    assert codes(findings) == ["empty_source"]


def test_a_mutated_row_refuses_the_jsonl_file(tmp_path):
    path = jsonl(tmp_path / "attempts.jsonl", [rsi(), rsi(verdict="pass", meta={"finish_reason": "tool_calls"})])
    rows, findings, digest = tv.verify_rsi_jsonl(path)
    assert rows == 2 and codes(findings) == ["truncated_pass"]
    assert findings[0]["where"].endswith("attempts.jsonl:2")
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_non_json_line_refuses_the_file(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"prompt": "p"}\nnot json\n')
    with pytest.raises(tv.Refused, match="not JSON"):
        tv.verify_rsi_jsonl(path)


# ---- Remnic exports: mutated records reject ------------------------------------------


def tamper(root: Path, *, content=None, drop=None, extra=None, unlisted_content=None):
    """Rewrite bundle.json the way a mutated store would (without touching the manifest)."""
    bundle = json.loads((root / "bundle.json").read_text())
    records = bundle["records"]
    if unlisted_content is not None:
        for record in records:
            if record["path"] in unlisted_content:
                record["content"] = unlisted_content[record["path"]]
    if drop is not None:
        bundle["records"] = [r for r in records if r["path"] != drop]
    if extra is not None:
        bundle["records"].append({"path": extra[0], "content": extra[1]})
    if content is not None:
        for record in bundle["records"]:
            if record["path"] in content:
                record["content"] = content[record["path"]]
    (root / "bundle.json").write_text(json.dumps(bundle))
    return root


def test_a_flipped_record_byte_is_rejected(tmp_path):
    root = export(tmp_path / "memory", {"facts/a.md": words(1)})
    original = json.loads((root / "bundle.json").read_text())["records"][0]["content"]
    tamper(root, content={"facts/a.md": original + " edited after the fact"})
    records, findings = tv.verify_remnic_export(root)
    assert records == [] and codes(findings) == ["manifest_mismatch"]
    assert "SHA-256 or size" in findings[0]["detail"]
    with pytest.raises(up.PackError):
        up._parse_remnic((root / "manifest.json").read_bytes(),
                         (root / "bundle.json").read_bytes(), f"{root}/")


def test_a_dropped_record_is_rejected(tmp_path):
    root = export(tmp_path / "memory", {"facts/a.md": words(1), "procedures/b.md": words(2)})
    tamper(root, drop="procedures/b.md")
    _records, findings = tv.verify_remnic_export(root)
    assert codes(findings) == ["manifest_mismatch"]
    assert "listed and has no record" in findings[0]["detail"]


def test_an_unlisted_record_is_rejected(tmp_path):
    root = export(tmp_path / "memory", {"facts/a.md": words(1)})
    tamper(root, extra=("facts/secret.md", words(9)))
    _records, findings = tv.verify_remnic_export(root)
    assert codes(findings) == ["manifest_mismatch"]
    assert "not listed once in the manifest" in findings[0]["detail"]


def test_a_rewritten_bundle_manifest_is_rejected(tmp_path):
    root = export(tmp_path / "memory", {"facts/a.md": words(1)})
    bundle = json.loads((root / "bundle.json").read_text())
    bundle["manifest"]["files"][0]["sha256"] = "0" * 64
    (root / "bundle.json").write_text(json.dumps(bundle))
    _records, findings = tv.verify_remnic_export(root)
    assert codes(findings) == ["manifest_mismatch"]
    assert "not the one beside it" in findings[0]["detail"]


def test_a_wrong_schema_version_is_rejected(tmp_path):
    root = export(tmp_path / "memory", {"facts/a.md": words(1)})
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["schemaVersion"] = 2
    (root / "manifest.json").write_text(json.dumps(manifest))
    _records, findings = tv.verify_remnic_export(root)
    assert codes(findings) == ["manifest_mismatch"]
    assert "version 1" in findings[0]["detail"]


def test_a_wiped_record_content_is_rejected_even_though_its_hash_was_rewritten(tmp_path):
    """A store wiped after signing rewrites both halves; an empty record is refused either way."""
    root = export(tmp_path / "memory", {"facts/a.md": words(1)})
    content = ""
    files = [{"path": "facts/a.md", "sha256": hashlib.sha256(content.encode()).hexdigest(),
              "bytes": len(content.encode())}]
    manifest = {"format": "openclaw-engram-export", "schemaVersion": 1, "files": files}
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "bundle.json").write_text(json.dumps(
        {"manifest": manifest, "records": [{"path": "facts/a.md", "content": content}]}))
    _records, findings = tv.verify_remnic_export(root)
    assert codes(findings) == ["empty_content"]


def test_an_export_without_records_is_rejected(tmp_path):
    root = export(tmp_path / "memory", {"facts/a.md": words(1)})
    bundle = json.loads((root / "bundle.json").read_text())
    bundle["records"] = []
    (root / "bundle.json").write_text(json.dumps(bundle))
    _records, findings = tv.verify_remnic_export(root)
    assert codes(findings) == ["manifest_mismatch"]


def test_a_directory_without_a_manifest_is_refused(tmp_path):
    with pytest.raises(tv.Refused, match="manifest.json: missing"):
        tv.verify_remnic_export(tmp_path / "memory")


# ---- the combined receipt and the CLI -------------------------------------------------


def test_verify_accepts_a_clean_set(tmp_path):
    root = export(tmp_path / "memory", {"facts/a.md": words(1)})
    path = jsonl(tmp_path / "attempts.jsonl", [rsi(), rsi(verdict="fail")])
    receipt = tv.verify([path], [root])
    assert receipt["ok"] is True and receipt["findings"] == []
    assert receipt["rsi"]["rows"] == 2 and receipt["remnic"]["records"] == 1


def test_verify_reports_both_kinds_of_mutation(tmp_path):
    root = export(tmp_path / "memory", {"facts/a.md": words(1)})
    tamper(root, content={"facts/a.md": "mutated content"})
    path = jsonl(tmp_path / "attempts.jsonl", [rsi(prompt="")])
    receipt = tv.verify([path], [root])
    assert receipt["ok"] is False and len(receipt["findings"]) == 2
    assert codes(receipt["rsi"]["findings"]) == ["empty_prompt"]
    assert codes(receipt["remnic"]["findings"]) == ["manifest_mismatch"]


def test_the_cli_exit_codes(tmp_path, capsys):
    good = jsonl(tmp_path / "good.jsonl", [rsi()])
    root = export(tmp_path / "memory", {"facts/a.md": words(1)})
    assert tv.main(["--rsi", str(good), "--remnic", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    bad = jsonl(tmp_path / "bad.jsonl", [rsi(verdict="forged")])
    assert tv.main(["--rsi", str(bad), "--remnic", str(root)]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["ok"] is False and codes(receipt["findings"]) == ["verdict_value"]
    with pytest.raises(SystemExit):
        tv.main([])
    code = tv.main(["--rsi", str(tmp_path / "missing.jsonl")])
    refused = json.loads(capsys.readouterr().out)
    assert code == 2 and refused["ok"] is False and "No such file" in refused["refused"]


def test_the_cli_refuses_a_directory_without_a_manifest(tmp_path, capsys):
    code = tv.main(["--remnic", str(tmp_path / "memory")])
    report = json.loads(capsys.readouterr().out)
    assert code == 2 and report["ok"] is False and "missing" in report["refused"]


# ---- the loader runs this gate ---------------------------------------------------------


def run(tmp_path, trace_rows, capsys):
    """One loader run over one RSI file against an unrelated training row."""
    train = jsonl(tmp_path / "train.jsonl", [{"prompt": words(30), "response": words(31)}])
    code = loader.main(["--rsi", str(jsonl(tmp_path / "attempts.jsonl", trace_rows)),
                        "--train", str(train)])
    return code, json.loads(capsys.readouterr().out)


def test_the_loader_loads_verified_rsi_rows(tmp_path, capsys):
    code, report = run(tmp_path, [rsi(), rsi(verdict="fail")], capsys)
    assert code == 0 and report["ok"] is True and report["kinds"]["rsi"]["rows"] == 2


def test_the_loader_refuses_a_mutated_rsi_row(tmp_path, capsys):
    code, report = run(tmp_path, [rsi(verdict="pass", meta={"finish_reason": "length"})], capsys)
    assert code == 2 and report["ok"] is False
    assert "truncated_pass" in report["refused"]


def test_the_loader_refuses_an_rsi_row_with_an_edited_verdict(tmp_path, capsys):
    code, report = run(tmp_path, [rsi(verdict="pass forever")], capsys)
    assert code == 2 and "verdict_value" in report["refused"]


def test_the_loader_refuses_a_mutated_remnic_export(tmp_path, capsys):
    root = export(tmp_path / "memory", {"facts/a.md": words(1)})
    tamper(root, content={"facts/a.md": "mutated"})
    train = jsonl(tmp_path / "train.jsonl", [{"prompt": words(30), "response": words(31)}])
    code = loader.main(["--remnic", str(root), "--train", str(train)])
    report = json.loads(capsys.readouterr().out)
    assert code == 2 and "SHA-256 or size" in report["refused"]
