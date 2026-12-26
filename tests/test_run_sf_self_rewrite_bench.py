"""Exercise the live driver with the llama-server wire contract, without a GPU."""
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import gguf
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_sf_self_rewrite_bench as bench
import sf_self_rewrite as sf
from sf_rewrite_backends import GGUFWeights, ModelScale

NAME = "blk.0.attn_output.weight"
BASE = torch.linspace(0.1, 2.0, steps=35).reshape(5, 7)


def test_gguf_adapter_roundtrip(tmp_path):
    backend = SimpleNamespace(materialize=lambda _name, weight: weight.float())
    direction = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.double)
    row = -0.25 * (BASE.double().T @ direction)
    arm = bench.Rank1Arm(backend, NAME, BASE, direction, row)
    path = tmp_path / "edit.gguf"
    arm.write(path, gguf, "qwen35")
    reader = gguf.GGUFReader(path)
    assert reader.fields["general.type"].contents() == "adapter"
    assert reader.fields["adapter.lora.alpha"].contents() == 1.0
    factors = {tensor.name: torch.tensor(tensor.data.copy()) for tensor in reader.tensors}
    assert factors[f"{NAME}.lora_a"].shape == (1, 7)
    assert factors[f"{NAME}.lora_b"].shape == (5, 1)
    assert torch.equal(BASE + factors[f"{NAME}.lora_b"] @ factors[f"{NAME}.lora_a"], arm[NAME])
    assert torch.allclose(arm[NAME][1], BASE[1] * 0.75)
    cmd = bench.server_command("llama-server", "base.gguf", context=16384, gpu_layers=-1,
                               port=1234, adapters=[path])
    assert cmd[cmd.index("--lora-scaled") + 1] == f"{path}:1"
    assert {"--lora-init-without-apply", "--no-context-shift"} <= set(cmd)


def stage_cases(tmp_path, split, n):
    path = tmp_path / f"{split}.json"
    rows = [dict(id=f"{split}-{i}", prompt=f"case {split}-{i}", answer="17") for i in range(n)]
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def fake_weights(self, path, *, context):
    self.path, self.context, self.gguf = path, context, gguf
    self.arch, self.scale = ("qwen4exp", ModelScale("qwen4_moe", 35)) if path.stem == "editor" else (
        "qwen35", ModelScale("qwen3_5", 9))
    self.reader = SimpleNamespace(fields={
        "general.file_type": SimpleNamespace(contents=lambda: gguf.LlamaFileType.MOSTLY_Q4_K_M),
        "tokenizer.chat_template": object(),
    })


@pytest.mark.parametrize("candidate_wins", [True, False])
def test_sealed_live_runner(candidate_wins, monkeypatch, tmp_path):
    launches, calls = [], []
    editor_actions = []

    class FakeServer:
        def __init__(self, _binary, model, *, adapters, **_kwargs):
            self.role = model.stem
            self.loras = list(adapters)
            self.closed = False
            self.tokenized = []
            launches.append(self)

        def close(self):
            self.closed = True

        def request(self, path, payload=None):
            assert not self.closed
            if path == "/lora-adapters":
                # Return IDs different from file order, with the list reversed.
                return [{"path": str(p), "id": i + 10, "scale": 0.0}
                        for i, p in reversed(list(enumerate(self.loras)))]
            if path == "/tokenize":
                assert payload["add_special"]
                self.tokenized.append(payload["content"])
                return {"tokens": [len(self.tokenized)] * len(payload["content"].split())}
            assert payload["cache_prompt"] is False and payload["stream"] is False
            lora = payload["lora"]
            assert len(lora) <= 1
            if lora:
                assert lora[0]["scale"] == 1.0 and 10 <= lora[0]["id"] < 10 + len(self.loras)
            is_candidate = lora == [{"id": 10, "scale": 1.0}]
            if path == "/v1/chat/completions":
                prompt = payload["messages"][0]["content"]
                if self.role == "editor":
                    assert "case reserved-" not in prompt
                    assert "dt_offset to null" in prompt
                    split, _status, history = json.loads(prompt.removeprefix(bench.BenchSession.protocol))
                    case = split["practice_ids"][0]
                    actions = [
                        dict(action="SAVE", name=NAME, direction=1, strength=0.25, dt_offset=None),
                        dict(action="READ", id=case, arm="EDIT"),
                        dict(action="GENERATE", ids=[case], seed=25),
                        dict(action="SUBMIT"),
                    ]
                    action = actions[len(editor_actions)]
                    if action["action"] == "GENERATE":
                        assert history[-1]["result"]["next_token"] == [{"id": 9, "logprob": -0.5}]
                    editor_actions.append(action["action"])
                    text = json.dumps(action)
                else:
                    calls.append((self, prompt, lora, payload["seed"]))
                    text = "17" if is_candidate and candidate_wins else "18"
                return {"usage": {"prompt_tokens": 300, "completion_tokens": 1},
                        "choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
            assert path == "/completion"
            ids = payload["prompt"]
            prompt = self.tokenized[ids[0] - 1]
            result = {"tokens_evaluated": len(ids), "tokens_predicted": 1, "truncated": False,
                      "stop_type": "eos", "content": "17"}
            if payload.get("n_probs"):
                assert is_candidate and payload["post_sampling_probs"] is False
                return {**result, "completion_probabilities": [{"top_logprobs": [{"id": 9, "logprob": -0.5}]}]}
            if "LIMIT" in prompt:
                result["content"] = re.search(r"LIMIT = (\d+)", prompt)[1]
            else:
                key = re.search(r"value for (\S+):", prompt)[1]
                result["content"] = dict(re.findall(r"ledger record (\S+) has value (\d+)", prompt))[key]
            return result

    monkeypatch.setattr(bench, "Server", FakeServer)
    monkeypatch.setattr(GGUFWeights, "__init__", fake_weights)
    monkeypatch.setattr(GGUFWeights, "targets", lambda _self: {NAME: ("rank1", (5, 7))})
    monkeypatch.setattr(GGUFWeights, "weight", lambda _self, _name: BASE.clone())
    monkeypatch.setattr(bench.subprocess, "run", lambda *_a, **_kw: SimpleNamespace(stdout="test version"))
    for name in ("editor.gguf", "target.gguf"):
        (tmp_path / name).touch()
    out, scratch = tmp_path / "out", tmp_path / "scratch"
    out.mkdir()
    scratch.mkdir()
    args = SimpleNamespace(**(sf.asdict(sf.Limits(tokens=16)) | dict(
        context=16384, startup_timeout=10, practice=stage_cases(tmp_path, "practice", 10),
        holdout=stage_cases(tmp_path, "reserved", 8), llama_server=Path("llama-server"),
        out=out, editor=tmp_path / "editor.gguf", target=tmp_path / "target.gguf",
        editor_gpu_layers=-1, target_gpu_layers=-1)))
    output = io.StringIO()
    assert bench.run(args, bench.Receipt(output), scratch) == (0 if candidate_wins else 2)
    assert all(server.closed for server in launches)
    assert editor_actions == ["SAVE", "READ", "GENERATE", "SUBMIT"]
    events = [json.loads(row) for row in output.getvalue().splitlines()]
    final = [server for server in launches if server.role == "target"][-1]
    assert len(final.loras) == 4
    assert len([e for e in events if e["event"] == "server_ready" and e["stage"] == "evaluation"]) == 1
    report = events[-1]["session"]
    assert set(report["gates"]) == set(sf.GATE_NAMES)
    assert report["gates"]["closed_5k"]["ctx_len"] >= 5000
    assert report["gates"]["niah_4k"]["ctx_len"] >= 4096
    assert report["gates"]["weight_outlier"]["limit"] == 2.0
    assert report["verdict"] == ("accepted" if candidate_wins else "rejected-safety-gates")
    assert (out / "accepted.gguf").exists() == candidate_wins
    assert bool(list(tmp_path.glob(".sf-holdout-*.spent"))) == candidate_wins
    assert "case reserved-" not in output.getvalue()
    assert "case practice-" not in output.getvalue()

    grouped = defaultdict(list)
    for server, prompt, lora, seed in calls:
        if server is final:
            grouped[prompt].append((lora[0]["id"] if lora else None, seed))
    practice = [runs for prompt, runs in grouped.items() if "case practice-" in prompt]
    reserved = [runs for prompt, runs in grouped.items() if "case reserved-" in prompt]
    assert len(practice) == 6
    for runs in practice:
        ids, seeds = zip(*runs, strict=True)
        assert len(set(ids)) == 3 and {None, 10} < set(ids)
        assert len(set(seeds)) == 1
    assert len(reserved) == (8 if candidate_wins else 0)
    assert all(len(runs) == 2 and runs[0][1] == runs[1][1] for runs in reserved)
