#!/usr/bin/env python3
"""Tests for scripts/role_lora_team.py (WB #316 OpenTeam role-LoRA milestone)."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import role_lora_team as rlt

torch.manual_seed(7)


# ------------------------------------------------------------- fixtures --
def tiny_base() -> nn.Sequential:
    torch.manual_seed(7)
    return nn.Sequential(nn.Linear(8, 16, dtype=torch.bfloat16), nn.Tanh(),
                         nn.Linear(16, 8, dtype=torch.bfloat16))


def corpus() -> list[dict]:
    rows = [
        {"task_id": "t-parity", "family": "parity tolerance gate", "prompt": "check parity",
         "solution": "verdict: pass"},
        {"task_id": "t-diff", "title": "review the diff", "prompt": "audit this diff",
         "solution": "two findings"},
        {"task_id": "t-plan", "family": "plan decomposition and route order", "prompt": "split the work",
         "solution": "three steps"},
    ]
    for index in range(3):
        rows.append({"task_id": f"t-code-{index}", "family": "decode bandwidth kernel",
                     "prompt": f"optimise kernel {index}", "solution": f"impl {index}"})
    return rows


def featurize(row: dict) -> tuple[torch.Tensor, torch.Tensor]:
    seed = int(row.get("task_id", "x").encode().hex()[-4:], 16) % 1000
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(8, generator=gen).to(torch.bfloat16),
            torch.randn(8, generator=gen).to(torch.bfloat16))


ADAPTERS = ["coder-lora", "p-lora", "c-lora", "r-lora", "v-lora", "one-lora", "nope", "boom", "twin", "twin"]


class StubHandler(BaseHTTPRequestHandler):
    """llama-server's contract: GET /lora-adapters lists adapters, POST replaces the active list."""

    def do_GET(self):  # noqa: N802 - stdlib naming
        if self.path != "/lora-adapters":
            self.send_error(404)
            return
        self._reply(self.server.listing)

    def do_POST(self):  # noqa: N802 - stdlib naming
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        log = self.server.log
        if self.path == "/lora-adapters":
            log.append(("swap", body))
            active = [ADAPTERS[entry["id"]] for entry in body]
            if "boom" in active:
                self.send_error(500)
                return
            self.server.active = active
            self._reply({"success": "nope" not in active})
        elif self.path == "/v1/chat/completions":
            log.append(("chat", body))
            self._reply(self.server.answer)
        else:
            self.send_error(404)

    def _reply(self, answer):
        payload = json.dumps(answer).encode()
        self.send_response(200)
        cut = self.command == "POST" and self.path == self.server.cut_reply_to
        self.send_header("Content-Length", str(len(payload) + cut))  # one byte too many: the reply is cut short
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # silence
        pass


@pytest.fixture()
def stub():
    server = HTTPServer(("127.0.0.1", 0), StubHandler)
    server.url, server.log = f"http://127.0.0.1:{server.server_port}", []
    server.active = list(ADAPTERS)  # llama-server starts with every adapter on
    server.listing = [{"id": index, "path": f"/loras/{index}/{name}.gguf", "scale": 1.0}
                      for index, name in enumerate(ADAPTERS)]
    server.answer = {"choices": [{"message": {"content": "stub-answer"}}]}
    server.cut_reply_to = None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


@pytest.fixture()
def stub_url(stub):
    return stub.url, stub.log


@pytest.fixture()
def trained(tmp_path: Path) -> dict[str, Path]:
    """Two role adapters trained enough to move visibly in BF16 arithmetic."""
    slices = rlt.slice_roles(corpus())
    dirs = {}
    for role in ("coder", "verifier"):
        out = tmp_path / f"role-{role}"
        rlt.train_role(tiny_base(), slices[role], out, featurize, r=8, epochs=40, lr=0.08)
        tensors = {}
        try:
            from safetensors.torch import load_file
            tensors = load_file(str(out / "adapter_model.safetensors"))
        except ImportError:  # pragma: no cover
            pass
        assert any((t != 0).any() for t in tensors.values()), f"{role} adapter did not train"
        dirs[role] = out
    return dirs


# --------------------------------------------------------------- slicing --
def test_default_rules_route_each_flavour():
    slices = rlt.slice_roles(corpus())
    assert [row["task_id"] for row in slices["verifier"]] == ["t-parity"]
    assert [row["task_id"] for row in slices["reviewer"]] == ["t-diff"]
    assert [row["task_id"] for row in slices["planner"]] == ["t-plan"]
    assert [row["task_id"] for row in slices["coder"]] == ["t-code-0", "t-code-1", "t-code-2"]


def test_explicit_mapping_overrides_the_rules():
    slices = rlt.slice_roles(corpus(), {"t-parity": "planner", "t-plan": "verifier"})
    assert [row["task_id"] for row in slices["planner"]] == ["t-parity"]
    assert [row["task_id"] for row in slices["verifier"]] == ["t-plan"]


def test_mapping_with_an_unknown_role_is_refused():
    with pytest.raises(rlt.Refused, match="unknown role"):
        rlt.slice_roles(corpus(), {"t-parity": "pilot"})


def test_run_team_refuses_an_unknown_mapping_role(stub_url):
    url, log = stub_url
    # the mapping must name an EXISTING task id, or it never fires at all
    with pytest.raises(rlt.Refused, match="wizard"):
        rlt.run_team(url, {"planner": "p-lora", "coder": "c-lora", "reviewer": "r-lora",
                           "verifier": "v-lora"}, corpus(), mapping={"t-parity": "wizard"})
    with pytest.raises(rlt.Refused, match="wizard"):
        rlt.role_for_row(corpus()[0], {"t-parity": "wizard"})
    assert log == []  # refused before any dispatch


def test_an_empty_coder_slice_is_refused():
    only_verification = [{"task_id": f"v{i}", "family": "parity check", "prompt": "p", "solution": "s"}
                         for i in range(4)]
    with pytest.raises(rlt.Refused, match="coder slice empty"):
        rlt.slice_roles(only_verification)


# ------------------------------------------------------------- role data --
def test_build_messages_shape_and_refusals():
    row = corpus()[0]
    message = rlt.build_messages("verifier", row)
    assert message["messages"][0]["content"] == rlt.ROLE_OPENINGS["verifier"]
    assert message["messages"][1]["content"] == "check parity"
    assert message["role"] == "verifier" and message["task_id"] == "t-parity"
    with pytest.raises(rlt.Refused, match="unknown role"):
        rlt.build_messages("pilot", row)
    for half in ({"prompt": "no answer"}, {"solution": "no question"}):
        with pytest.raises(rlt.Refused, match="prompt/solution"):
            rlt.build_messages("coder", {"task_id": "x", **half})


def test_build_datasets_manifest_and_fact_equality(tmp_path: Path):
    out = rlt.build_datasets(corpus(), tmp_path / "ds")
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["rows_total"] == 6 and manifest["generalist"] == 6
    assert manifest["counts"] == {"planner": 1, "coder": 3, "reviewer": 1, "verifier": 1}
    role_tasks = []
    for role in rlt.ROLES:
        for line in (out / "sft" / f"role-{role}.jsonl").read_text().splitlines():
            row = json.loads(line)
            assert row["messages"][0]["content"] == rlt.ROLE_OPENINGS[role]
            role_tasks.append(row["task_id"])
    generalist_tasks = [json.loads(line)["task_id"]
                        for line in (out / "sft" / "generalist.jsonl").read_text().splitlines()]
    assert sorted(role_tasks) == sorted(generalist_tasks)
    with pytest.raises(rlt.Refused, match="exists already"):
        rlt.build_datasets(corpus(), out)


# ------------------------------------------------------------ adapter IO --
def test_wrapping_requires_bf16_and_finds_layers():
    assert len(rlt.wrap_linears(tiny_base(), r=4, alpha=8.0)) == 2
    with pytest.raises(rlt.Refused, match="BF16"):
        rlt.wrap_linears(nn.Sequential(nn.Linear(8, 8)), r=4, alpha=8.0)
    with pytest.raises(rlt.Refused, match="no Linear"):
        rlt.wrap_linears(nn.Tanh(), r=4, alpha=8.0)


def test_disabled_wrapper_is_structurally_the_base():
    base = tiny_base()
    wrapped = rlt.wrap_linears(base, r=4, alpha=8.0)
    x = torch.randn(4, 8).to(torch.bfloat16)
    with torch.no_grad():
        for wrapper in wrapped:
            wrapper.detach_base()
        after = base(x)
        for wrapper in wrapped:  # junk in the dormant adapters must not leak
            wrapper.A.normal_()
            wrapper.B.normal_()
        assert torch.equal(base(x), after)


def test_train_role_end_to_end_and_receipt(tmp_path: Path):
    base = tiny_base()
    rows = rlt.slice_roles(corpus())["coder"]
    out = tmp_path / "role-coder"
    meta = rlt.train_role(base, rows, out, featurize, r=4, epochs=2)
    assert meta["optimizer"] == "kahan-bf16-adamw" and meta["rows"] == 3
    assert meta["steps"] == 6 and meta["final_loss"] is not None
    config = json.loads((out / "adapter_config.json").read_text())
    assert config["role"] == "coder" and config["r"] == 4 and config["layers"] == 2
    receipt = [json.loads(line) for line in (out / "train_receipt.jsonl").read_text().splitlines()]
    assert len(receipt) == 6 and all("kahan_comp_norm" in row for row in receipt)
    assert (out / "adapter_model.safetensors").exists()
    with pytest.raises(rlt.Refused, match="exists already"):
        rlt.train_role(tiny_base(), rows, out, featurize)
    with pytest.raises(rlt.Refused, match="empty role slice"):
        rlt.train_role(tiny_base(), [], tmp_path / "role-none", featurize)


# -------------------------------------------------------------- hot swap --
def test_attach_changes_outputs_and_detach_is_exact(tmp_path: Path):
    from safetensors.torch import save_file

    def adapter(name: str, fill: float) -> Path:
        base = tiny_base()
        wrapped = rlt.wrap_linears(base, r=8, alpha=16.0)
        out = tmp_path / name
        out.mkdir()
        save_file({f"A.{i}": torch.full_like(w.A, fill) for i, w in enumerate(wrapped)}
                  | {f"B.{i}": torch.full_like(w.B, fill / 4) for i, w in enumerate(wrapped)},
                  str(out / "adapter_model.safetensors"))
        (out / "adapter_config.json").write_text("{}")
        return out

    coder_dir, verifier_dir = adapter("role-coder", 0.5), adapter("role-verifier", 2.0)
    base = tiny_base()
    host = rlt.AdapterHost(rlt.wrap_linears(base, r=8, alpha=16.0))
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(6, 8, generator=gen).to(torch.bfloat16)
    with torch.no_grad():
        base_out = base(x)
        host.attach("coder", coder_dir)
        coder_out = base(x)
        assert not torch.equal(base_out, coder_out)
        host.attach("verifier", verifier_dir)
        assert not torch.equal(base(x), coder_out)
        host.detach()
        assert torch.equal(base(x), base_out)  # bit-exact base round trip
        assert host.current is None


def test_host_rejects_a_mismatched_adapter(tmp_path: Path, trained: dict[str, Path]):
    dirs = trained
    wide = nn.Sequential(nn.Linear(8, 16, dtype=torch.bfloat16), nn.Tanh(),
                         nn.Linear(16, 12, dtype=torch.bfloat16))
    host = rlt.AdapterHost(rlt.wrap_linears(wide, r=8, alpha=16.0))
    with pytest.raises(rlt.Refused, match="does not match"):
        host.attach("coder", dirs["coder"])


def test_host_ignores_a_redundant_attach(tmp_path: Path, trained: dict[str, Path], monkeypatch):
    dirs = trained
    host = rlt.AdapterHost(rlt.wrap_linears(tiny_base(), r=8, alpha=16.0))
    loads = []
    import safetensors.torch as st
    original_load = st.load_file
    monkeypatch.setattr(st, "load_file",
                        lambda path, *a, **k: (loads.append(path), original_load(path))[1])
    host.attach("coder", dirs["coder"])
    host.attach("coder", dirs["coder"])  # redundant: must not hit the disk again
    assert host.current == "coder"
    assert len(loads) == 1


def test_detach_zeroes_the_dormant_tensors(tmp_path: Path, trained: dict[str, Path]):
    host = rlt.AdapterHost(rlt.wrap_linears(tiny_base(), r=8, alpha=16.0))
    host.attach("coder", trained["coder"])
    host.detach()
    assert host.current is None
    for wrapper in host.wrapped:
        assert not wrapper.enabled
        assert wrapper.A.abs().sum() == 0 and wrapper.B.abs().sum() == 0


def test_host_refuses_an_adapter_with_too_few_layers(tmp_path: Path):
    from safetensors.torch import save_file
    host = rlt.AdapterHost(rlt.wrap_linears(tiny_base(), r=8, alpha=16.0))
    first = host.wrapped[0]
    partial = tmp_path / "partial"
    partial.mkdir()
    save_file({"A.0": torch.zeros_like(first.A), "B.0": torch.zeros_like(first.B)},
              str(partial / "adapter_model.safetensors"))
    (partial / "adapter_config.json").write_text("{}")
    with pytest.raises(rlt.Refused, match="layers"):
        host.attach("coder", partial)


def filled_adapter(out: Path, wrapped, fill: float, **changes) -> Path:
    from safetensors.torch import save_file
    tensors = {f"{part}.{index}": torch.full_like(getattr(wrapper, part), fill)
               for index, wrapper in enumerate(wrapped) for part in "AB"} | changes.get("tensors", {})
    for name in changes.get("without", ()):
        del tensors[name]
    out.mkdir()
    save_file(tensors, str(out / "adapter_model.safetensors"))
    return out


@pytest.mark.parametrize(("changes", "why"), [
    ({"tensors": {"A.1": torch.ones(8, 5)}}, "layer 1 does not match"),
    ({"tensors": {"B.1": torch.ones(5, 8)}}, "layer 1 does not match"),
    ({"without": ["A.1"], "tensors": {"C.1": torch.ones(1)}}, "layer 1 does not match"),
    ({"without": ["B.1"], "tensors": {"C.1": torch.ones(1)}}, "layer 1 does not match"),
    ({"tensors": {"C.1": torch.ones(1)}}, "2.5 layers"),
])
def test_a_refused_adapter_changes_nothing(tmp_path: Path, changes, why):
    base = tiny_base()
    host = rlt.AdapterHost(rlt.wrap_linears(base, r=8, alpha=16.0))
    x = torch.ones(1, 8, dtype=torch.bfloat16)
    with torch.no_grad():
        plain = base(x)
        bad = filled_adapter(tmp_path / "bad", host.wrapped, 2.0, **changes)
        with pytest.raises(rlt.Refused, match=why):
            host.attach("coder", bad)
        assert host.current is None and torch.equal(base(x), plain)
        host.attach("planner", filled_adapter(tmp_path / "good", host.wrapped, 0.5))
        planner = base(x)
        assert not torch.equal(planner, plain)
        with pytest.raises(rlt.Refused, match=why):
            host.attach("coder", bad)
        assert host.current == "planner" and torch.equal(base(x), planner)
        host.detach()
        assert torch.equal(base(x), plain)


def test_a_new_adapter_for_the_same_role_is_loaded(tmp_path: Path):
    base = tiny_base()
    host = rlt.AdapterHost(rlt.wrap_linears(base, r=8, alpha=16.0))
    x = torch.ones(1, 8, dtype=torch.bfloat16)
    old, new = (filled_adapter(tmp_path / name, host.wrapped, fill) for name, fill in (("v1", 0.25), ("v2", 0.5)))
    with torch.no_grad():
        host.attach("coder", old)
        first = base(x)
        host.attach("coder", new)
        assert not torch.equal(base(x), first)
        host.attach("coder", old)
        assert torch.equal(base(x), first)


def test_an_unreadable_adapter_file_is_refused(tmp_path: Path):
    host = rlt.AdapterHost(rlt.wrap_linears(tiny_base(), r=8, alpha=16.0))
    with pytest.raises(rlt.Refused, match="cannot load"):
        host.attach("coder", tmp_path)  # no file
    (tmp_path / "adapter_model.safetensors").write_bytes(b"cut short")
    with pytest.raises(rlt.Refused, match="cannot load"):
        host.attach("coder", tmp_path)


def test_adapter_scale_is_alpha_over_r():
    base = tiny_base()
    wrapped = rlt.wrap_linears(base, r=8, alpha=16.0)
    wrapper = wrapped[0]
    x = torch.randn(2, wrapper.A.shape[1]).to(torch.bfloat16)
    with torch.no_grad():
        wrapper.A.normal_()
        wrapper.B.normal_()
        got = wrapper(x)
        delta = torch.nn.functional.linear(
            torch.nn.functional.linear(x, wrapper.A), wrapper.B) * (wrapper.alpha / wrapper.r)
        want = wrapper.inner(x) + delta
        assert torch.equal(got, want)


def test_endpoint_refusal_is_a_hard_stop(stub_url):
    url, _ = stub_url
    swapper = rlt.EndpointSwapper(url)
    with pytest.raises(rlt.Refused, match="server refused"):
        swapper.attach("coder", "nope")  # 200 with success:false
    assert swapper.current is None


def test_cli_refuses_an_existing_receipt(tmp_path: Path, stub_url):
    url, _ = stub_url
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps(row) + "\n" for row in corpus()))
    out = tmp_path / "receipt.json"
    adapters = ["planner=p-lora", "coder=c-lora", "reviewer=r-lora", "verifier=v-lora"]
    assert rlt.main(["run", "--endpoint", url, "--rows", str(rows),
                     "--adapters", *adapters, "--out", str(out)]) == 0
    assert rlt.main(["run", "--endpoint", url, "--rows", str(rows),
                     "--adapters", *adapters, "--out", str(out)]) == 44


def test_manifest_digest_is_the_real_corpus_digest(tmp_path: Path):
    import hashlib
    out = rlt.build_datasets(corpus(), tmp_path / "ds")
    manifest = json.loads((out / "manifest.json").read_text())
    want = hashlib.sha256(json.dumps(corpus(), sort_keys=True, default=str).encode()).hexdigest()
    assert manifest["corpus_sha256"] == want


# ---------------------------------------------------------- endpoint swap --
def test_endpoint_swapper_posts_and_fails_closed(stub_url):
    url, log = stub_url
    swapper = rlt.EndpointSwapper(url)
    swapper.attach("coder", "coder-lora")
    assert log[-1] == ("swap", [{"id": ADAPTERS.index("coder-lora"), "scale": 1.0}])
    swapper.attach("coder", "coder-lora")  # no redundant POST
    assert sum(1 for kind, _ in log if kind == "swap") == 1
    swapper.attach("coder", None)
    assert log[-1] == ("swap", [])
    with pytest.raises(rlt.Refused, match="failed"):
        swapper.attach("coder", "boom")
    with pytest.raises(rlt.Refused, match="failed"):
        rlt.EndpointSwapper("http://127.0.0.1:9").attach("coder", "x")


@pytest.mark.parametrize("name", ["missing", "twin"])
def test_endpoint_swapper_refuses_a_missing_or_ambiguous_name(stub_url, name):
    url, log = stub_url
    with pytest.raises(rlt.Refused, match="need exactly one"):
        rlt.EndpointSwapper(url).attach("coder", name)
    assert log == []


def test_detaching_a_fresh_server_turns_its_adapters_off(stub):
    rlt.EndpointSwapper(stub.url).attach("coder", None)
    assert stub.active == []


def test_a_swap_with_a_lost_reply_is_not_trusted(stub):
    swapper = rlt.EndpointSwapper(stub.url)
    swapper.attach("planner", "p-lora")
    stub.cut_reply_to = "/lora-adapters"
    with pytest.raises(rlt.Refused, match="failed"):
        swapper.attach("coder", "c-lora")
    assert stub.active == ["c-lora"]  # the server did swap
    stub.cut_reply_to = None
    swapper.attach("planner", "p-lora")
    assert stub.active == ["p-lora"]


@pytest.mark.parametrize("listing", [{"error": "loading"}, [{"id": 0}], [{"path": "/loras/c-lora.gguf"}], [1]])
def test_an_unusable_adapter_list_is_refused(stub, listing):
    stub.listing = listing
    with pytest.raises(rlt.Refused, match="no usable adapter list"):
        rlt.EndpointSwapper(stub.url).attach("coder", "c-lora")
    assert stub.log == []


# ------------------------------------------------------------- team runs --
def test_run_team_swaps_per_role_and_records_provenance(stub_url):
    url, log = stub_url
    result = rlt.run_team(url, {"planner": "p-lora", "coder": "c-lora", "reviewer": "r-lora",
                                "verifier": "v-lora"}, corpus())
    assert result["kind"] == "team-run"
    assert result["swaps"] >= len({row["role"] for row in result["rows"]})
    by_task = {row["task_id"]: row for row in result["rows"]}
    assert by_task["t-parity"]["role"] == "verifier" and by_task["t-parity"]["adapter"] == "v-lora"
    assert by_task["t-code-0"]["adapter"] == "c-lora"
    assert all(row["text"] == "stub-answer" for row in result["rows"])
    chats = [body for kind, body in log if kind == "chat"]
    assert chats[0]["messages"][0]["content"].startswith("You are the")
    with pytest.raises(rlt.Refused, match="no adapter registered"):
        rlt.run_team(url, {"coder": "c-lora"}, corpus())


def test_run_team_generalist_arm_never_swaps(stub_url):
    url, _ = stub_url
    result = rlt.run_team(url, {}, corpus(), generalist="one-lora")
    assert result["swaps"] == 1  # attach once, then hold
    assert {row["adapter"] for row in result["rows"]} == {"one-lora"}


TEAM = {"planner": "p-lora", "coder": "c-lora", "reviewer": "r-lora", "verifier": "v-lora"}
TEAM_SPECS = [f"{role}={name}" for role, name in TEAM.items()]


@pytest.mark.parametrize("answer", [
    {"error": {"message": "context overflow"}}, {"choices": []}, {"choices": [{"message": {}}]},
    {"choices": [{"message": {"content": None}}]}, [], "text",
])
def test_a_reply_without_text_is_not_an_empty_answer(stub, answer):
    stub.answer = answer
    with pytest.raises(rlt.Refused, match="'t-parity' has no text"):
        rlt.run_team(stub.url, TEAM, corpus())


def test_an_empty_answer_is_recorded(stub):
    stub.answer = {"choices": [{"message": {"content": ""}}]}
    assert {row["text"] for row in rlt.run_team(stub.url, TEAM, corpus())["rows"]} == {""}


def test_a_completion_cut_short_is_refused(stub):
    stub.cut_reply_to = "/v1/chat/completions"
    with pytest.raises(rlt.Refused, match="completion for 't-parity' failed"):
        rlt.run_team(stub.url, TEAM, corpus())


def test_run_team_checks_the_rows_before_the_first_request(stub):
    with pytest.raises(rlt.Refused, match="wizard"):
        rlt.run_team(stub.url, TEAM, corpus(), {"t-code-2": "wizard"})  # the last row
    with pytest.raises(rlt.Refused, match="no rows"):
        rlt.run_team(stub.url, TEAM, [])
    assert stub.log == []


@pytest.mark.parametrize("row", [
    {"task_id": "t-bare", "family": "decode kernel", "input": "sum the list", "answer": "REFERENCE-42"},
    {"task_id": "t-blank", "prompt": "  ", "solution": "REFERENCE-42"},
    {"task_id": "t-number", "prompt": 7, "solution": "REFERENCE-42"},
])
def test_a_row_without_a_prompt_is_not_sent_as_itself(stub, row):
    """The row's own JSON was the prompt, reference answer included."""
    with pytest.raises(rlt.Refused, match=rf"1 row.s. have no prompt .*: {row['task_id']}\."):
        rlt.run_team(stub.url, TEAM, [*corpus(), row])  # the last row
    assert stub.log == []


def test_every_request_is_greedy_and_the_receipt_says_so(stub):
    """No sampling option was sent, so llama-server drew each answer at its default temperature."""
    for arm in ({"adapters": TEAM}, {"adapters": {}, "generalist": "one-lora"}):
        stub.log.clear()
        receipt = rlt.run_team(stub.url, rows=corpus(), **arm)
        chats = [body for kind, body in stub.log if kind == "chat"]
        assert len(chats) == len(corpus())
        assert all(body["temperature"] == 0 for body in chats)
        assert all("REFERENCE" not in json.dumps(body) and "solution" not in json.dumps(body)
                   for body in chats)
        assert receipt["sampling"] == {"temperature": 0}


# -------------------------------------------------------------------- cli --
def test_an_existing_receipt_is_refused_before_the_run(tmp_path: Path, stub):
    rows, out = tmp_path / "rows.jsonl", tmp_path / "receipt.json"
    rows.write_text("".join(json.dumps(row) + "\n" for row in corpus()))
    out.write_text("old")
    assert rlt.main(["run", "--endpoint", stub.url, "--rows", str(rows),
                     "--adapters", *TEAM_SPECS, "--out", str(out)]) == 44
    assert stub.log == [] and out.read_text() == "old"


@pytest.mark.parametrize("specs", [["planner"], ["planner="], ["=p-lora"], ["pilot=p-lora"], ["generalist=one-lora"],
                                   ["planner=p-lora", "planner=c-lora"]])
def test_swap_check_refuses_a_bad_adapter_argument(stub, specs, capsys):
    assert rlt.main(["swap-check", "--endpoint", stub.url, "--adapters", *specs]) == 44
    assert "refused: adapter" in capsys.readouterr().err
    assert stub.log == []


def test_swap_check_attaches_and_detaches_every_role(stub, capsys):
    assert rlt.main(["swap-check", "--endpoint", stub.url, "--adapters", *TEAM_SPECS]) == 0
    assert json.loads(capsys.readouterr().out) == {"checked": list(TEAM)}
    active = [[ADAPTERS[entry["id"]] for entry in body] for _, body in stub.log]
    assert active == [step for name in TEAM.values() for step in ([name], [])]


def test_a_refused_build_leaves_nothing_behind(tmp_path: Path):
    rows = [*corpus(), {"task_id": "t-code-9", "prompt": "no solution"}]
    with pytest.raises(rlt.Refused, match="t-code-9"):
        rlt.build_datasets(rows, tmp_path / "ds")
    assert not (tmp_path / "ds").exists()
    rlt.build_datasets(corpus(), tmp_path / "ds")


def test_cli_build_run_and_refusals(tmp_path: Path, stub_url):
    url, log = stub_url
    corpus_path = tmp_path / "corpus.jsonl"
    corpus_path.write_text("".join(json.dumps(row) + "\n" for row in corpus()))
    ds = tmp_path / "ds"
    assert rlt.main(["build", "--corpus", str(corpus_path), "--out", str(ds)]) == 0
    assert (ds / "manifest.json").exists()
    out = tmp_path / "receipt.json"
    adapters = ["planner=p-lora", "coder=c-lora", "reviewer=r-lora", "verifier=v-lora"]
    assert rlt.main(["run", "--endpoint", url, "--rows", str(corpus_path),
                     "--adapters", *adapters, "--out", str(out)]) == 0
    assert json.loads(out.read_text())["rows"]
    assert rlt.main(["run", "--endpoint", url, "--rows", str(corpus_path),
                     "--adapters", "coder=c-lora", "--out", str(tmp_path / "r2.json")]) == 44
    assert rlt.main(["run", "--endpoint", url, "--rows", str(corpus_path),
                     "--adapters", "pilot=x", "--out", str(tmp_path / "r3.json")]) == 44
    assert rlt.main(["swap-check", "--endpoint", url, "--adapters", *adapters]) == 0
    assert rlt.main(["swap-check", "--endpoint", url, "--adapters", "pilot=x"]) == 44
    assert sum(1 for kind, _ in log if kind == "swap") >= 8  # attach+detach per role
