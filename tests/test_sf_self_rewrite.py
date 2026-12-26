"""No downloads or production checkpoints; only small CPU/backend doubles."""
from __future__ import annotations

import json
import re
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import sf_rewrite_backends as backends
import sf_self_rewrite as sf


NAME = "model.layers.0.mlp.down_proj.weight"
DT = "model.layers.1.linear_attn.dt_bias"
QWEN4 = backends.ModelScale("qwen4_moe", 35)
QWEN9 = backends.ModelScale("qwen3_5", 9)
QWEN30 = backends.ModelScale("qwen3_5", 30)
GEMMA = backends.ModelScale("gemma4_unified", 12)
SAVE = {"action": "SAVE", "name": NAME, "direction": 0, "strength": 0.1, "dt_offset": None}


class Target:
    def __init__(self, scale=QWEN9):
        self.scale = scale
        self.original = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        self.live = None
        self.calls = []
        self.short = False
        self.bad_closed = False
        self.bad_niah = False
        self.bad_replication = False
        self.bad_reserved = False

    def targets(self):
        result = {NAME: ("rank1", tuple(self.original.shape))}
        if self.scale.family == "qwen3_5":
            result[DT] = ("dt_bias", (2,))
        return result

    def weight(self, name):
        return self.original.clone() if name == NAME else torch.tensor([1.0, 2.0])

    def materialize(self, name, weight):
        return weight.float()

    @contextmanager
    def arm(self, replacements):
        assert self.live is None
        self.live = ("base" if not replacements else
                     "edit" if torch.equal(replacements[NAME][1], self.original[1]) else "placebo")
        try:
            yield self
        finally:
            self.live = None

    def token_count(self, prompt):
        if self.short:
            return 1024
        return 4096 if "ledger" in prompt else 5120

    def read(self, prompt):
        assert self.live is not None
        self.calls.append((self.live, None, prompt))
        return [{"id": 0, "logprob": -0.25}]

    def complete(self, prompt, *, seed, tokens, sample, chat):
        assert self.live is not None
        self.calls.append((self.live, seed, prompt))
        if not chat:
            if "ledger" in prompt:
                key = re.search(r"value for (k\d)", prompt)[1]
                value = re.search(rf"ledger record {key} has value (\d+)", prompt)[1]
                bad = self.bad_niah and self.live == "edit" and key == "k0"
            else:
                value = re.search(r"LIMIT = (\d+)", prompt)[1]
                bad = self.bad_closed and self.live == "edit"
            return backends.Generation("999" if bad else value, False)
        bad = self.bad_reserved if prompt.startswith("reserved") else self.bad_replication
        return backends.Generation("yes" if self.live == "edit" and not bad else "no", False)


class Editor:
    scale = QWEN4

    def __init__(self, actions):
        self.actions = iter(actions)
        self.prompts = []
        self.closed = False

    @contextmanager
    def arm(self, replacements):
        assert replacements == {}
        try:
            yield self
        finally:
            self.closed = True

    def complete(self, prompt, **_kwargs):
        self.prompts.append(prompt)
        answer = next(self.actions)
        return backends.Generation(answer if isinstance(answer, str) else json.dumps(answer), False)


def cases(prefix, n):
    return tuple(sf.Case(f"{prefix}-{i}", f"{prefix} question {i}", "yes") for i in range(n))


def reserve(tmp_path, practice, *, verifier="exact", answer="yes"):
    path = tmp_path / "held.json"
    rows = [dict(asdict(row), verifier=verifier, answer=answer) for row in cases("reserved", 8)]
    path.write_text(json.dumps(rows))
    return sf.ReservedHoldout(path, practice)


def gate_verifier(replication):
    verifier = sf.SharedVerifier({sf.Split.REPLICATION: tuple(c for rows in replication.values() for c in rows)})
    verifier.freeze("submit")
    return verifier


@pytest.mark.parametrize("arch,count,label", [
    ("qwen4_moe", 35, QWEN4), ("qwen4exp", 35, QWEN4), ("qwen35", 9, QWEN9),
    ("qwen3_5", 27, QWEN30), ("gemma4_unified", 12, GEMMA), ("gemma4", 12, GEMMA),
])
def test_scale_uses_total_count_and_architecture(arch, count, label):
    assert backends.model_scale(arch, count * 10**9) == label


@pytest.mark.parametrize("arch,count", [("qwen4_moe", 3), ("qwen3_5_moe", 30), ("gemma4", 26), ("llama", 35)])
def test_scale_rejects_wrong_families_and_counts(arch, count):
    with pytest.raises(sf.Refused, match="architecture/total"):
        backends.model_scale(arch, count * 10**9)


@pytest.mark.parametrize("editor,target", [(QWEN9, QWEN9), (GEMMA, GEMMA), (QWEN30, QWEN9),
                                           (QWEN4, QWEN30), (QWEN4, QWEN4), (GEMMA, QWEN9)])
def test_cross_scale_refuses_other_pairs(editor, target):
    with pytest.raises(sf.Refused, match="cross-scale"):
        backends.require_cross_scale(editor, target)


def test_cross_scale_and_native_targets():
    for target in (QWEN9, GEMMA):
        backends.require_cross_scale(QWEN4, target)
    assert backends.tensor_role(NAME, (8, 8), GEMMA, gguf=False) == "rank1"
    assert backends.tensor_role(DT, (8,), QWEN9, gguf=False) == "dt_bias"
    assert backends.tensor_role(DT, (8,), GEMMA, gguf=False) is None
    assert backends.tensor_role("blk.0.ffn_down_shexp.weight", (8, 8), QWEN4, gguf=True) == "rank1"
    assert backends.tensor_role("blk.0.ssm_dt.bias", (8,), QWEN9, gguf=True) == "dt_bias"
    assert backends.tensor_role("blk.0.ssm_dt.bias", (8,), GEMMA, gguf=True) is None
    for name in ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight",
                 "model.layers.0.mlp.router.weight"):
        assert backends.tensor_role(name, (8, 8), QWEN9, gguf=False) is None


@pytest.mark.parametrize("message", [
    '```python\nimport os\n```', 'WITHDRAW', '{"action":"OPEN","file":"reserved.json"}',
    '{"action":"SUBMIT","action":"WITHDRAW"}', '{"action":"WITHDRAW","extra":1}',
    '{"action":"LIST","page":NaN}', '{"action":"LIST","page":0}{"action":"SUBMIT"}',
])
def test_protocol_rejects_code_malformed_and_unlisted_commands(message):
    with pytest.raises(sf.Refused):
        sf.read_action(message)


def test_protocol_accepts_one_action_after_closed_reasoning():
    assert sf.read_action('<think>review</think>\n{"action":"WITHDRAW"}') == {"action": "WITHDRAW"}


def test_edit_is_rank_one_finite_and_audited_with_native_dtype():
    target = Target()
    patch = sf.prepare(target, NAME, [1, 0], 0.1, 0.1)
    assert torch.linalg.matrix_rank(patch.after[NAME] - target.original).item() == 1
    torch.testing.assert_close(patch.after[DT], torch.tensor([1.1, 2.1]))
    torch.testing.assert_close(target.original, patch.before[NAME])
    assert len(patch.fingerprint()) == 64
    assert patch.fingerprint() != sf.prepare(target, NAME, 0, 0.2, 0.1).fingerprint()
    for seed in sf.GATE_SEEDS:
        arms, geometry = sf.placebo(target, patch, seed)
        assert geometry["pass"]
        assert geometry["delta_ratio"] == pytest.approx(1.0, rel=sf.CONCEPT_TOL)
        torch.testing.assert_close(arms[DT], patch.after[DT])


@pytest.mark.parametrize("direction,strength,offset", [(True, 0.1, None), ([0, 0], 0.1, None),
    ([float("inf"), 0], 0.1, None), (0, 0.0, None), (0, 1.1, None), (0, 0.2, 0.7)])
def test_edit_refuses_malformed_or_unbounded_values(direction, strength, offset):
    with pytest.raises(sf.Refused):
        sf.prepare(Target(), NAME, direction, strength, offset)


def test_gemma_only_rank_one_and_no_dt_bias():
    patch = sf.prepare(Target(GEMMA), NAME, 0, 0.1, None)
    assert set(patch.after) == {NAME}
    with pytest.raises(sf.Refused, match="only Qwen GDN"):
        sf.prepare(Target(GEMMA), NAME, 0, 0.1, 0.1)


def test_dtype_rounding_and_scalar_replacements_refused():
    target = Target()
    x = target.original
    with pytest.raises(sf.Refused, match="rescale"):
        sf.checked_replacement(target, NAME, x, x * 2)
    with pytest.raises(sf.Refused, match="rounded-away"):
        sf.checked_replacement(target, NAME, x, x.double() + 1e-12)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("direction", [1, [1.0, -0.5, 0.25, 0.0, 0.75]])
def test_tiled_prepare_matches_dense_edit_bytes(monkeypatch, dtype, direction):
    monkeypatch.setattr(sf, "_RANK1_TILE_VALUES", 11)  # 2 rows per tile, a short tail
    target = Target(GEMMA)
    target.original = torch.tensor([[0.0, -0.0, 2.0, 1.0, 1.7],
                                    [3.0, -1.0, -2.0, 0.5, -1.3],
                                    [2.0, 1.0, 0.0, -0.0, 0.5],
                                    [4.0, -1.0, 2.0, 0.0, 2.3],
                                    [-2.0, 3.0, 0.1, -1.9, 1.0]], dtype=dtype)
    target.materialize = lambda name, work: work.to(dtype)
    before = target.original.clone()
    edit = sf.prepare(target, NAME, direction, 0.37, None)
    dense = before.double()
    expected = (dense - 0.37 * torch.outer(edit.direction, dense.T @ edit.direction)).to(dtype)
    assert torch.equal(edit.after[NAME].view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(edit.before[NAME].view(torch.uint8), before.view(torch.uint8))
    assert torch.equal(target.original.view(torch.uint8), before.view(torch.uint8))


def test_tiled_scalar_gate_keeps_global_and_late_edit_decisions(monkeypatch):
    monkeypatch.setattr(sf, "_RANK1_TILE_VALUES", 3)
    target = Target()
    original = torch.tensor([[4., 1., 2., -4.], [0., 3., -2., 1.]])
    rescaled = original.double() * 0.5
    with pytest.raises(sf.Refused, match="global tensor rescale"):
        sf.checked_replacement(target, NAME, original, rescaled)
    rescaled[-1, -1] += 0.125
    assert torch.equal(sf.checked_replacement(target, NAME, original, rescaled), rescaled.float())


@pytest.mark.parametrize("failure,key", [(None, None), ("bad_closed", "closed_5k"),
    ("bad_niah", "niah_4k"), ("bad_replication", "paired_seed")])
def test_real_wsp_gate_suite(failure, key):
    target = Target()
    if failure:
        setattr(target, failure, True)
    edit = sf.prepare(target, NAME, 0, 0.1, None)
    replication = {seed: cases(f"r-{seed}", 2) for seed in sf.GATE_SEEDS}
    gates = sf.run_safety_gates(target, edit, replication=replication, tokens=16, check=lambda: None,
                               verifier=gate_verifier(replication))
    assert tuple(gates) == sf.GATE_NAMES
    if key:
        assert not gates[key]["pass"]
    else:
        assert all(g["pass"] for g in gates.values())
    assert gates["weight_outlier"]["limit"] == 2.0
    assert gates["closed_5k"]["ctx_len"] == 5120
    assert gates["niah_4k"]["ctx_len"] == 4096
    for split in replication.values():
        for case in split:
            paired = [(arm, seed) for arm, seed, text in target.calls if text.startswith(case.prompt + "\n")]
            assert {arm for arm, _ in paired} == {"edit", "base", "placebo"}
            assert len({seed for _, seed in paired}) == 1


def test_outlier_growth_and_unmeasured_weights_veto():
    for base, after in (
        (torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[1.0, 2.0], [3.0, 80.0]])),
        (torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 3.0]]),
         torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 5.0]])),
    ):
        target = Target()
        target.original = base
        patch = sf.Prepared(NAME, torch.tensor([1.0, 0.0], dtype=torch.float64),
                            {NAME: base}, {NAME: after})
        replication = {seed: cases(f"r-{seed}", 2) for seed in sf.GATE_SEEDS}
        gates = sf.run_safety_gates(target, patch, replication=replication, tokens=16, check=lambda: None,
                                   verifier=gate_verifier(replication))
        assert not gates["weight_outlier"]["pass"]


def test_gates_refuse_short_actual_context():
    target = Target()
    target.short = True
    patch = sf.prepare(target, NAME, 0, 0.1, None)
    with pytest.raises(sf.Refused, match="1024 tokens"):
        sf.run_safety_gates(target, patch, replication={}, tokens=16, check=lambda: None, verifier=gate_verifier({}))


@pytest.mark.parametrize("broken", [*sf.GATE_NAMES, "missing", "truthy"])
def test_every_gate_is_required_before_reserved_holdout(tmp_path, monkeypatch, broken):
    practice = cases("practice", 10)
    held = reserve(tmp_path, practice)
    gates = {gate: {"pass": gate != broken} for gate in sf.GATE_NAMES}
    if broken == "missing":
        gates.pop("weight_outlier")
    if broken == "truthy":
        gates["concept_country"]["pass"] = 1
    monkeypatch.setattr(sf, "run_safety_gates", lambda *_args, **_kwargs: gates)
    editor = Editor([SAVE, {"action": "SUBMIT"}])
    receipt, artifact = sf.Session(editor, Target(), practice, held, sf.Limits(tokens=16)).run()
    assert receipt["verdict"] == "rejected-safety-gates"
    assert artifact is None and not held.claim.exists()


@pytest.mark.parametrize("bad_holdout", [False, True])
def test_submit_is_terminal_and_scores_one_private_holdout(tmp_path, bad_holdout):
    practice = cases("practice", 12)
    held = reserve(tmp_path, practice)
    target = Target()
    target.bad_reserved = bad_holdout
    editor = Editor([SAVE, {"action": "SUBMIT"}, {"action": "WITHDRAW"}])
    session = sf.Session(editor, target, practice, held, sf.Limits(tokens=16))
    receipt, artifact = session.run()
    assert receipt["decision"] == "SUBMIT" and receipt["turns"] == 2
    assert held.claim.read_text().strip() == receipt["candidate_digest"]
    assert editor.closed and not any("reserved-" in text or "p_one_sided" in text for text in editor.prompts)
    for split in session.replication.values():
        assert not any(row.id + '"' in prompt for row in split for prompt in editor.prompts)
    assert (artifact is not None) is (not bad_holdout)
    assert receipt["verdict"] == ("rejected-holdout" if bad_holdout else "accepted")
    with pytest.raises(sf.Refused, match="cannot be resumed"):
        session.run()
    patch = sf.prepare(target, NAME, 0, 0.1, None)
    with pytest.raises(sf.Refused, match="already been spent"):
        held.evaluate(target, patch, sf.Limits(tokens=16), lambda: None, verifier=session.verifier)
    assert target.live is None


@pytest.mark.parametrize("actions,verdict", [([SAVE, {"action": "WITHDRAW"}], "withdrawn"),
    ([{"action": "SUBMIT"}], "refused"), (["not json", "still not json"], "withdrawn")])
def test_withdraw_empty_submit_and_turn_limit_never_spend(tmp_path, actions, verdict):
    practice = cases("practice", 10)
    held = reserve(tmp_path, practice)
    receipt, artifact = sf.Session(Editor(actions), Target(), practice, held,
                                   sf.Limits(turns=len(actions), tokens=16)).run()
    assert receipt["verdict"] == verdict and receipt["turns"] == len(actions)
    assert artifact is None and not held.claim.exists()


def test_practice_budget_and_private_lookup(tmp_path):
    practice = cases("practice", 10)
    holdout = reserve(tmp_path, practice)
    editor = Editor([])
    target = Target()
    session = sf.Session(editor, target, practice, holdout, sf.Limits(tokens=16, passes=1, writes=1))
    key = next(iter(session.practice))
    private = session.replication[sf.GATE_SEEDS[0]][0].id
    editor.actions = iter([SAVE, SAVE, {"action": "READ", "id": "reserved-0", "arm": "BASE"},
                           {"action": "READ", "id": private, "arm": "BASE"},
                           {"action": "GENERATE", "ids": [key], "seed": 9},
                           {"action": "READ", "id": key, "arm": "EDIT"}, {"action": "WITHDRAW"}])
    receipt, edit = session.run()
    assert receipt["writes"] == receipt["passes"] == 1
    assert edit is None and not holdout.claim.exists()
    assert "forward pass budget exhausted" in editor.prompts[-1]
    assert any("unknown practice ID" in prompt for prompt in editor.prompts)
    assert any("write budget exhausted" in prompt for prompt in editor.prompts)


def test_split_duplicate_prompt_or_id_is_refused(tmp_path):
    practice = cases("practice", 10)
    path = tmp_path / "held.json"
    held = list(cases("reserved", 8))
    held[0] = sf.Case("other", "  Practice   QUESTION 0  ", "yes")
    path.write_text(json.dumps([asdict(row) for row in held]))
    with pytest.raises(sf.Refused, match="duplicate case ID or normalized prompt"):
        sf.ReservedHoldout(path, practice)


def test_hf_reads_and_samples_real_tiny_qwen_without_downloading():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    class Batch(dict):
        def to(self, device):
            return Batch({key: value.to(device) for key, value in self.items()})

    class Tokenizer:
        def __call__(self, *_args, **_kwargs):
            return Batch(input_ids=torch.tensor([[1, 3]]), attention_mask=torch.tensor([[1, 1]]))

        def decode(self, ids, **_kwargs):
            return " ".join(map(str, ids.tolist()))

    config = Qwen3Config(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=16,
                         bos_token_id=1, eos_token_id=2, pad_token_id=0)
    engine = backends.HFBackend.__new__(backends.HFBackend)
    engine.model, engine.tokenizer, engine.context = Qwen3ForCausalLM(config).eval(), Tokenizer(), 16
    assert len(engine.read("fixture")) == 5
    kwargs = dict(seed=17, tokens=3, sample=True, chat=False)
    first = engine.complete("fixture", **kwargs)
    assert first == engine.complete("fixture", **kwargs)
    with pytest.raises(sf.Refused, match="exceeds model context"):
        engine.complete("fixture", **{**kwargs, "tokens": 15})


def test_hf_arm_restores_weights_even_on_exception():
    engine = backends.HFBackend.__new__(backends.HFBackend)
    original = torch.ones(2, 2)
    engine.params = {NAME: torch.nn.Parameter(original.clone())}
    engine.active = False
    with pytest.raises(RuntimeError, match="failed scoring"):
        with engine.arm({NAME: torch.zeros(2, 2)}):
            torch.testing.assert_close(engine.params[NAME], torch.zeros(2, 2))
            with pytest.raises(sf.Refused, match="overlap"):
                with engine.arm({}):
                    pytest.fail("entered a nested HF arm")
            raise RuntimeError("failed scoring")
    torch.testing.assert_close(engine.params[NAME], original)
    assert not engine.active


def test_gguf_arm_stages_only_candidate_and_closes_on_error(tmp_path, monkeypatch):
    engine = backends.LlamaCppBackend.__new__(backends.LlamaCppBackend)
    engine.path, engine.scratch = tmp_path / "base.gguf", tmp_path
    engine.path.write_bytes(b"base")
    engine.context, engine.gpu_layers, engine.runtime = 8192, 0, None
    seen = []

    def construct(**settings):
        path = Path(settings["model_path"])
        seen.append((path, path.read_bytes()))
        return SimpleNamespace(close=lambda: seen.append("closed"))

    engine.llama = construct
    stages = []
    monkeypatch.setattr(engine, "_stage",
                        lambda path, replacements: (stages.append(path), path.write_bytes(b"candidate")))
    with engine.arm({}):
        assert seen[-1] == (engine.path, b"base")
    with pytest.raises(RuntimeError, match="failed scoring"):
        with engine.arm({NAME: torch.zeros(2, 2)}):
            assert seen[-1][1] == b"candidate"
            raise RuntimeError("failed scoring")
    # The armed file is content-addressed and kept for the backend's life:
    # the runtime closed, the staged copy persists for identical re-arms.
    assert seen[-1] == "closed" and seen[-2][0].exists()
    assert engine.path.read_bytes() == b"base" and engine.runtime is None
    with engine.arm({NAME: torch.zeros(2, 2)}):
        assert seen[-1][0] == seen[-3][0]  # same staged path, no rewrite
    assert len(stages) == 1


def test_gguf_staging_roundtrips_unchanged_and_modified_tensors(tmp_path):
    gguf = pytest.importorskip("gguf")
    import numpy as np

    source, staged = tmp_path / "base.gguf", tmp_path / "staged.gguf"
    writer = gguf.GGUFWriter(source, "qwen35")
    writer.add_string("general.name", "tiny fixture")
    writer.add_tensor("blk.0.ffn_down.weight", np.arange(8, dtype=np.float16).reshape(2, 4))
    writer.add_tensor("token_embd.weight", np.arange(8, dtype=np.float16).reshape(2, 4))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    engine = backends.LlamaCppBackend.__new__(backends.LlamaCppBackend)
    engine.gguf, engine.arch, engine.reader = gguf, "qwen35", gguf.GGUFReader(source)
    engine.rows = {t.name: t for t in engine.reader.tensors}
    base_bytes = source.read_bytes()
    engine._stage(staged, {"blk.0.ffn_down.weight": torch.ones(2, 4)})
    saved = {t.name: t for t in gguf.GGUFReader(staged).tensors}
    assert saved["blk.0.ffn_down.weight"].data.dtype == np.float32
    np.testing.assert_array_equal(saved["blk.0.ffn_down.weight"].data, np.ones((2, 4)))
    np.testing.assert_array_equal(saved["token_embd.weight"].data, engine.rows["token_embd.weight"].data)
    assert source.read_bytes() == base_bytes


class FastJudge:
    scale = GEMMA

    def __init__(self):
        self.requests = []

    @contextmanager
    def arm(self, replacements):
        assert replacements == {}
        yield self

    def complete(self, prompt, **_kwargs):
        request = json.loads(prompt.split("\n", 1)[1])
        self.requests.append(request)
        return backends.Generation(json.dumps(["abstain"] * len(request["answers"])), False)


class EditorAndFlagship(Editor):
    def __init__(self, actions, *, abstain=False):
        super().__init__(actions)
        self.judgements = []
        self.abstain = abstain
        self.arm_number = 0

    @contextmanager
    def arm(self, replacements):
        assert replacements == {}
        self.arm_number += 1
        yield self
        self.closed = True

    def complete(self, prompt, **kwargs):
        if self.arm_number == 1:
            return super().complete(prompt, **kwargs)
        assert self.closed  # the editing arm must be closed before judgement
        payload = json.loads(prompt.split("\n", 1)[1])
        self.judgements.append(payload)
        labels = ["abstain" if self.abstain else "pass" if answer == "yes" else "fail"
                  for answer in payload["answers"]]
        return backends.Generation(json.dumps(labels), False)


def test_semantic_replication_escalates_paired_groups_after_editor_exit(tmp_path):
    practice = tuple(sf.Case(row.id, row.prompt, "affirmative", "semantic") for row in cases("practice", 12))
    held = reserve(tmp_path, practice)
    fast = FastJudge()
    editor = EditorAndFlagship([SAVE, {"action": "SUBMIT"}])
    session = sf.Session(editor, Target(), practice, held, sf.Limits(tokens=16), fast_verifier=fast)
    receipt, artifact = session.run()
    assert receipt["verdict"] == "accepted" and artifact is not None
    assert receipt["verifier"]["practice"]["tier3_groups"] == 0
    assert receipt["verifier"]["replication"]["tier2_groups"] == 6
    assert receipt["verifier"]["replication"]["tier3_groups"] == 6
    assert receipt["verifier"]["reserved"]["tier3_groups"] == 0  # exact holdout stays deterministic
    assert all(payload["answers"] == ["no", "yes"] for payload in editor.judgements)
    assert all("reserved" not in request["question"] for request in fast.requests)
    assert all(request["question"] not in prompt for request in editor.judgements for prompt in editor.prompts)


@pytest.mark.parametrize("abstain", [False, True])
def test_semantic_holdout_bypasses_fast_and_cannot_retry_or_feed_back(tmp_path, abstain):
    practice = cases("practice", 12)
    held = reserve(tmp_path, practice, verifier="semantic", answer="affirmative")
    fast = FastJudge()
    editor = EditorAndFlagship([SAVE, {"action": "SUBMIT"}], abstain=abstain)
    session = sf.Session(editor, Target(), practice, held, sf.Limits(tokens=16), fast_verifier=fast)
    receipt, artifact = session.run()
    assert receipt["verdict"] == ("rejected-holdout" if abstain else "accepted")
    assert (artifact is not None) == (not abstain)
    assert len(editor.judgements) == 8 and not fast.requests
    assert receipt["holdout"]["ungraded_pairs"] == (8 if abstain else 0)
    assert not any("reserved question" in p or "affirmative" in p for p in editor.prompts)
    assert "reserved question" not in json.dumps(receipt)
    assert held.claim.exists()
    # A new file, IDs, oracle, and order cannot re-spend the same questions.
    renamed = tmp_path / "renamed.json"
    renamed.write_text(json.dumps([asdict(sf.Case(f"relabeled-{i}", row.prompt.upper(), "changed"))
                                   for i, row in enumerate(reversed(held.cases))]))
    clone = sf.ReservedHoldout(renamed, practice)
    assert clone.claim == held.claim and clone.commitment != held.commitment


def test_related_variants_do_not_leak_into_practice_from_replication():
    originals = tuple(sf.Case(row.id, row.prompt, row.answer, group=f"group-{i}")
                      for i, row in enumerate(cases("practice", 10)))
    cases_with_variants = originals + tuple(sf.Case(row.id + "-variant", row.prompt + " variant", "yes",
                                                     group=row.group) for row in originals)
    public, private = sf.partition_practice(cases_with_variants)
    assert (public, private) == sf.partition_practice(tuple(reversed(cases_with_variants)))
    private_groups = {row.split_group for rows in private.values() for row in rows}
    assert len(private_groups) == 6
    assert not private_groups.intersection(row.split_group for row in public)


def test_semantic_practice_requires_separate_supported_fast_verifier(tmp_path):
    practice = tuple(sf.Case(row.id, row.prompt, "affirmative", "semantic") for row in cases("practice", 10))
    held = reserve(tmp_path, practice)
    target = Target()
    with pytest.raises(sf.Refused, match="requires --fast-verifier"):
        sf.Session(Editor([]), target, practice, held)
    for invalid in (target, Target(QWEN30)):
        with pytest.raises(sf.Refused, match="separate local"):
            sf.Session(Editor([]), target, practice, held, fast_verifier=invalid)
