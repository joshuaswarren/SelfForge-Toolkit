"""CPU-only checks for the Routing Entropy scorer and CBS post-filter."""

import json
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import routing_entropy as re


def test_full_softmax_in_nats_and_stability():
    assert re.routing_entropy(torch.zeros(1, 1, 32)) == pytest.approx(math.log(32))
    logits = torch.tensor([[[60000, -60000]]], dtype=torch.float16)
    assert re.routing_entropy(logits) == 0.0
    p = [0.1, 0.2, 0.7]
    expected = -sum(q * math.log(q) for q in p)
    assert re.routing_entropy(torch.tensor(p).log()[None, None, :]) == pytest.approx(expected)


def test_deep_half_last_five_valid_tokens_not_entropy_of_mean():
    # Three layers: skip layer 0. Valid generated positions 1,2,3,5,6,7:
    # position 1 falls off the tail and neither 4 nor 8 contributes.
    x = torch.zeros(3, 9, 2)
    x[1:, [2, 3, 5, 6, 7], 0] = 1000
    x[2, 7, 0] = 0  # only one of ten selected distributions is uniform
    mask = [1, 1, 1, 1, 0, 1, 1, 1, 0]
    assert re.routing_entropy(x, generated_start=1, attention_mask=mask) == pytest.approx(math.log(2) / 10)


def test_short_response_excludes_prompt_and_right_padding():
    x = torch.zeros(2, 7, 3)
    x[1, 5, 1] = 500
    assert re.routing_entropy(x, generated_start=5, attention_mask=[1] * 6 + [0]) == 0


@pytest.mark.parametrize(
    "logits, kwargs",
    [
        (torch.empty(0, 2, 3), {}),
        (torch.zeros(2, 3), {}),
        (torch.zeros(1, 1, 1), {}),
        ([[[math.inf, 0]]], {}),
        ([[[0, -math.inf]]], {}),
        ([[[0, math.nan]]], {}),
        ([[[1, 0]]], {"generated_start": -1}),
        ([[[1, 0]]], {"generated_start": 1}),
        ([[[1, 0]]], {"attention_mask": [0]}),
        ([[[1, 0]]], {"attention_mask": [1, 1]}),
        ([[[1, 0]]], {"attention_mask": [2]}),
    ],
)
def test_bad_logits_and_empty_responses_fail_closed(logits, kwargs):
    with pytest.raises(ValueError):
        re.routing_entropy(logits, **kwargs)


class TupleGate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        logits = x.flatten(0, 1)
        weights, indices = logits.softmax(-1).topk(2)
        return logits, weights, indices


def block(gate):
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.gate = gate
    layer.mlp.gate_proj = torch.nn.Identity()  # must not register here
    return layer


def test_hook_scores_same_forward_without_replay_or_gradient_changes():
    model = torch.nn.ModuleList(
        [block(torch.nn.Identity()), block(torch.nn.Linear(4, 4)), block(TupleGate())]
    )
    x = torch.arange(48, dtype=torch.float32).reshape(2, 6, 4).requires_grad_()
    mask = torch.tensor([[0, 1, 0, 1, 0, 0], [1, 1, 1, 1, 1, 1]])
    with re.capture_routing_entropy(model, mask) as scores:
        a = model[0].mlp.gate(x)
        b = model[1].mlp.gate(x)
        c, _, _ = model[2].mlp.gate(x)
    assert model[2].mlp.gate.calls == 1
    assert all(not m._forward_hooks for m in model.modules())
    layers = torch.stack([a, b, c.reshape_as(a)])
    expected = [re.routing_entropy(layers[:, i], attention_mask=mask[i]) for i in range(2)]
    assert scores == pytest.approx(expected)
    c.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def test_hook_removes_itself_after_model_error():
    model = block(torch.nn.Identity())
    with pytest.raises(RuntimeError, match="interrupted"):
        with re.capture_routing_entropy(model, torch.ones(1, 2)):
            raise RuntimeError("interrupted")
    assert not model.mlp.gate._forward_hooks


def test_reject_missing_repeated_or_incompatible_gates():
    mask = torch.ones(1, 2)
    with pytest.raises(ValueError, match="no mlp.gate"):
        with re.capture_routing_entropy(torch.nn.Linear(2, 3), mask):
            pass
    model = block(torch.nn.Identity())
    x = torch.zeros(1, 2, 8)
    for calls in ([], [x, x], [(x, x)], [(x, x.long(), None)], [x[:, :1]], [x.long()], [x + math.nan]):
        with pytest.raises(ValueError):
            with re.capture_routing_entropy(model, mask):
                for value in calls:
                    model.mlp.gate(value)
        assert not model.mlp.gate._forward_hooks


def test_hook_rejects_topk_only_output():
    model = block(torch.nn.Identity())
    model.mlp.gate.num_experts = 32
    with pytest.raises(ValueError, match="all experts"):
        with re.capture_routing_entropy(model, torch.ones(1, 2)):
            model.mlp.gate(torch.ones(2, 8))


def test_cbs_postfilter_is_inclusive_stable_and_cannot_rescue_drops():
    kept = {
        "schema": "cbs-trace/1",
        "task_id": "t",
        "answer": "4",
        "maj_answer": "5",
        "trace": {"text": "two plus two", "H_route": 1.25},
        "cbs_score": -3.1,
    }
    dropped = {"kept": False, "outcome": "dropped_budget", "H_route": 0.0}
    raw = {"task_id": "r", "trace": "raw", "router_logits": [[[1, 1], [0, 1000]]], "generated_start": 1}
    rows = [kept, dropped, {"H_route": 1.26}, raw]
    assert list(re.filter_traces(iter(rows), 1.25)) == [{**kept, "H_route": 1.25}, {**raw, "H_route": 0}]
    assert "H_route" not in kept and "H_route" not in raw
    assert [r["H_route"] for r in re.filter_traces(rows)] == [1.25, 1.26, 0]


@pytest.mark.parametrize(
    "row",
    [{}, {"trace": "text"}, {"H_route": True}, {"H_route": -1}, {"H_route": math.nan}, {"H_route": math.inf}],
)
def test_missing_or_corrupt_trace_score_is_not_zero(row):
    with pytest.raises(ValueError):
        list(re.filter_traces([row]))


@pytest.mark.parametrize("limit", [-1, math.inf, math.nan])
def test_invalid_threshold(limit):
    with pytest.raises(ValueError):
        list(re.filter_traces([], limit))


def test_cli_reads_nested_logits_and_emits_only_passing_jsonl(tmp_path, capsys):
    path = tmp_path / "cbs-mine-kept.jsonl"
    row = {
        "task_id": "ok",
        "trace": {"text": "proof", "router_logits": [[[0, 500], [0, 0]]], "attention_mask": [1, 0]},
    }
    path.write_text(json.dumps(row) + '\n\n{"task_id":"other","H_route":0.3}\n')
    assert re.main([str(path), "--max-entropy", "0"]) == 0
    assert json.loads(capsys.readouterr().out) == {**row, "H_route": 0}
