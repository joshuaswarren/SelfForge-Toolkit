"""Tests for scripts/promote_flagship.py."""
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import promote_flagship as pf


def test_default_flagship_repo_is_selfforge_35b():
    a = pf.build_parser().parse_args(["--from-repo", "o/r=a.gguf"])
    assert a.flagship_repo == "joshuaswarren/SelfForge-35B"


def test_parse_file_spec_and_from_repo():
    assert pf.parse_file_spec("a.gguf") == ("a.gguf", "a.gguf")
    assert pf.parse_file_spec("src/a.gguf:a.gguf") == ("src/a.gguf", "a.gguf")
    c = pf.parse_from_repo_arg("joshuaswarren/SelfForge-35B-Gen7-GGUF=SelfForge-35B-Gen7-Q4_K_M.gguf")
    assert c == pf.CopySpec(
        src_repo="joshuaswarren/SelfForge-35B-Gen7-GGUF",
        src_path="SelfForge-35B-Gen7-Q4_K_M.gguf",
        dst_path="SelfForge-35B-Gen7-Q4_K_M.gguf",
    )
    with pytest.raises(ValueError):
        pf.parse_from_repo_arg("missing-equals")


def test_check_collisions_refuses_overwriting_prior_generations():
    existing = {"SelfForge-35B-gen4-Q4_K_M.gguf", "SelfForge-35B-Gen6-Q4_K_M.gguf"}
    assert pf.check_collisions(["SelfForge-35B-Gen7-Q4_K_M.gguf"], existing) == []
    assert pf.check_collisions(["SelfForge-35B-gen4-Q4_K_M.gguf"], existing) == [
        "SelfForge-35B-gen4-Q4_K_M.gguf"
    ]
    assert pf.check_collisions(
        ["SelfForge-35B-gen4-Q4_K_M.gguf"], existing, allow_overwrite=True
    ) == []


def test_expand_mlx_repo_files_skips_gitattributes():
    specs = pf.expand_mlx_repo_files(
        "joshuaswarren/SelfForge-35B-Gen7-MLX-4bit",
        [".gitattributes", "config.json", "model-00001-of-00007.safetensors"],
        "SelfForge-35B-Gen7-MLX-4bit",
    )
    assert [s.dst_path for s in specs] == [
        "SelfForge-35B-Gen7-MLX-4bit/config.json",
        "SelfForge-35B-Gen7-MLX-4bit/model-00001-of-00007.safetensors",
    ]


def test_dryrun_prints_flagship_plan(capsys, tmp_path):
    gguf = tmp_path / "SelfForge-35B-Gen7-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF")
    rc = pf.main([
        "--dryrun",
        "--from-repo", "joshuaswarren/SelfForge-35B-Gen7-GGUF=SelfForge-35B-Gen7-Q8_0.gguf",
        "--local-file", str(gguf),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "joshuaswarren/SelfForge-35B" in out
    assert "COPY  joshuaswarren/SelfForge-35B-Gen7-GGUF:SelfForge-35B-Gen7-Q8_0.gguf" in out
    assert "SelfForge-35B-Gen7-Q4_K_M.gguf" in out


PROMOTE = ["--from-repo", "o/staging=new.gguf"]


@pytest.fixture
def commits(monkeypatch):
    """Stand in for huggingface_hub; collects every commit a promotion makes."""
    made = []

    class HfApi:
        def __init__(self, token=None):
            pass

        def list_repo_files(self, repo, repo_type):
            return ["old.gguf"]

        def create_commit(self, **kw):
            made.append(kw)
            return types.SimpleNamespace(oid="abc", commit_url="https://example.invalid/abc")

    hub = types.ModuleType("huggingface_hub")
    hub.HfApi = HfApi
    hub.CommitOperationAdd = hub.CommitOperationCopy = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setenv("HF_TOKEN", "test-token")
    return made


def test_promotes_new_artifact(commits):
    assert pf.main(PROMOTE) == 0
    assert len(commits) == 1
    assert commits[0]["operations"][0]["path_in_repo"] == "new.gguf"


def test_existing_artifact_still_requires_explicit_overwrite(commits):
    args = ["--from-repo", "o/staging=old.gguf"]
    assert pf.main(args) == 2
    assert commits == []
    assert pf.main([*args, "--allow-overwrite"]) == 0
    assert len(commits) == 1
