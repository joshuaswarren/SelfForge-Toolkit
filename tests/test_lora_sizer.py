import json
import math
import subprocess
import sys

import pytest

from selfforge.__main__ import main
from selfforge.lora_sizer import (
    CapacityPoint,
    TargetModule,
    capacity_curve,
    fisher_wilks_curve,
    fit_log_logistic,
    read_calibration_jsonl,
    recommend_layout,
    recommend_rank,
    score_live_jsonl,
    score_offline_jsonl,
)


def jsonl(tmp_path, rows, name="rows.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return path


def test_offline_nll_and_token_weighted_loss(tmp_path):
    path = jsonl(tmp_path, [
        {"nlls": [math.log(2), 2 * math.log(2)]},
        {"nll": 3 * math.log(2), "num_tokens": 3},
        {"loss": 2 * math.log(2), "num_tokens": 5},
    ])
    result = score_offline_jsonl(path)
    assert result.supervised_tokens == 10
    assert result.bits == pytest.approx(16)
    assert result.bits_per_token == pytest.approx(1.6)
    path = jsonl(tmp_path, [{"loss": 2, "num_tokens": 7}], "bits.jsonl")
    assert score_offline_jsonl(path, unit="bits").bits == 14


@pytest.mark.parametrize("row, message", [
    ([], "JSON object"),
    ({"loss": 1}, "num_tokens"),
    ({"nll": -0.5, "num_tokens": 1}, "finite"),
    ({"nlls": [True]}, "finite"),
    ({"nlls": [float("nan")]}, "finite"),
    ({"nlls": [float("inf")]}, "finite"),
    ({"nlls": []}, "non-empty"),
    ({"nlls": [1], "num_tokens": 2}, "does not match"),
    ({"loss": 1, "nll": 1, "num_tokens": 1}, "exactly one"),
    ({"loss": 1, "num_tokens": 0}, "num_tokens"),
    ({"loss": 1, "num_tokens": 1.5}, "num_tokens"),
])
def test_offline_bad_rows_include_location(tmp_path, row, message):
    path = jsonl(tmp_path, [{"nlls": [1]}, row])
    with pytest.raises(ValueError, match=rf"rows\.jsonl:2: .*{message}"):
        score_offline_jsonl(path)


def test_offline_empty_or_malformed_file(tmp_path):
    path = jsonl(tmp_path, [])
    with pytest.raises(ValueError, match="no supervised tokens"):
        score_offline_jsonl(path)
    path.write_text("\n{broken", encoding="utf-8")
    with pytest.raises(ValueError, match=r"rows\.jsonl:2:"):
        score_offline_jsonl(path)


@pytest.fixture
def fake_lm():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    class FakeLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(3, 1)
            self.config = SimpleNamespace(max_position_embeddings=4)
            self.logits = torch.log(torch.tensor([[.4, .5, .1], [.5, .25, .25],
                                                  [.125, .125, .75], [.8, .1, .1]], dtype=torch.float64))
            self.inputs = []

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, input_ids, use_cache):
            assert not self.training and not use_cache and torch.is_inference_mode_enabled()
            self.inputs.append(input_ids.tolist()[0])
            return SimpleNamespace(logits=self.logits[:input_ids.shape[1]].unsqueeze(0))

    return FakeLM()


def test_live_exact_causal_shift_and_mask(tmp_path, fake_lm):
    path = jsonl(tmp_path, [
        {"input_ids": [2, 1, 0, 1], "labels": [-100, 1, -100, 1]},
        {"input_ids": [0, 2, 1], "labels": [-100, -100, 1]},
    ])
    result = score_live_jsonl(path, fake_lm, load_tokenizer=lambda: pytest.fail("pretokenized rows need no tokenizer"))
    assert result.bits == pytest.approx(1 + 3 + 2, abs=1e-13)
    assert result.supervised_tokens == 3
    assert fake_lm.inputs == [[2, 1, 0, 1], [0, 2, 1]]
    assert fake_lm.training


@pytest.mark.parametrize("row, message", [
    ({"input_ids": [0, 1], "labels": [0, 1]}, "first token"),
    ({"input_ids": [0, 1], "labels": [-100, -100]}, "no supervised tokens"),
    ({"input_ids": [0, 1], "labels": [-100, 2]}, "equal input_ids"),
    ({"input_ids": [0, 1], "labels": [1]}, "aligned"),
    ({"input_ids": [0, 9], "labels": [-100, 9]}, "model's input vocabulary"),
    ({"input_ids": [0, 1, 0, 1, 1], "labels": [-100, -100, -100, 1, 1]}, "no truncation"),
    ({"input_ids": [0, 1], "labels": [-100, 1], "attention_mask": [1, 0]}, "unpadded"),
    ({"messages": [{"role": "user", "content": "prompt"}]}, "no assistant turn"),
    ({"prompt": "question", "target": "answer"}, "chat template"),
])
def test_live_rejects_inexact_rows(tmp_path, fake_lm, row, message):
    with pytest.raises(ValueError, match=rf"rows\.jsonl:1: .*{message}"):
        score_live_jsonl(jsonl(tmp_path, [row]), fake_lm)
    assert fake_lm.training and not fake_lm.inputs


@pytest.fixture
def tiny_hf_model():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    vocab = {word: i for i, word in enumerate(("[UNK]", "user", "assistant", "a", "b", "c"))}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    template = ("{% for m in messages %}{{ m.role }} "
                "{% if m.role == 'assistant' %}{% generation %}{{ m.content }} {% endgeneration %}"
                "{% else %}{{ m.content }} {% endif %}{% endfor %}")
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                                     chat_template=template)
    config = transformers.GPT2Config(vocab_size=len(vocab), n_positions=16, n_embd=8, n_layer=1,
                                     n_head=1, bos_token_id=0, eos_token_id=0)
    with torch.random.fork_rng():
        torch.manual_seed(6)
        model = transformers.GPT2LMHeadModel(config).eval()
    return model, tokenizer


def test_live_hf_chat_mask_matches_explicit_labels(tmp_path, tiny_hf_model):
    model, tokenizer = tiny_hf_model
    messages = [{"role": "user", "content": "b"}, {"role": "assistant", "content": "a"},
                {"role": "user", "content": "a b"}]
    chats = [
        {"messages": messages, "chosen": [{"role": "assistant", "content": "c b"}],
         "rejected": [{"role": "assistant", "content": "a a a a"}]},
        {"prompt": "a", "response": "b c"},
    ]
    token_rows = [
        {"input_ids": [1, 4, 2, 3, 1, 3, 4, 2, 5, 4],
         "labels": [-100, -100, -100, 3, -100, -100, -100, -100, 5, 4]},
        {"input_ids": [1, 3, 2, 4, 5], "labels": [-100, -100, -100, 4, 5]},
    ]
    live = score_live_jsonl(jsonl(tmp_path, chats), model, tokenizer)
    assert live.supervised_tokens == 5
    assert live == score_live_jsonl(jsonl(tmp_path, token_rows, "tokens.jsonl"), model)
    assert not model.training
    with pytest.raises(ValueError, match="5-token limit"):
        score_live_jsonl(tmp_path / "rows.jsonl", model, tokenizer, max_length=5)
    tokenizer.chat_template = "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}"
    with pytest.raises(ValueError, match="no supervised tokens"):
        score_live_jsonl(tmp_path / "rows.jsonl", model, tokenizer)


def test_fisher_wilks_endpoints_concavity_and_article_scale():
    curve = fisher_wilks_curve(512, 1024)
    assert curve == fisher_wilks_curve(1024, 512)
    assert curve[0] == 0
    assert curve[-1] == 512 * 1024 / (2 * math.log(2))
    gains = [b - a for a, b in zip(curve, curve[1:])]
    assert all(a > b > 0 for a, b in zip(gains, gains[1:]))
    assert curve[1] / (512 + 1024) == pytest.approx(1.40, rel=0.04)
    assert curve[128] / (128 * (512 + 1024)) == pytest.approx(.97, rel=.025)
    assert fisher_wilks_curve(1, 7) == (0, 7 / (2 * math.log(2)))
    with pytest.raises(ValueError, match="smaller matrix dimension"):
        fisher_wilks_curve(10, 20, max_rank=11)


def test_finite_fisher_wilks_gaussian_svd():
    pytest.importorskip("numpy")
    curve = fisher_wilks_curve(2, 2, samples=5000, seed=51)
    assert curve == fisher_wilks_curve(2, 2, samples=5000, seed=51)
    # For 2x2 iid normal entries E[sigma_max^2] = 2 + pi/2.
    assert curve[1] == pytest.approx((2 + math.pi / 2) / (2 * math.log(2)), rel=0.01)
    assert curve[-1] == 4 / (2 * math.log(2))
    assert fisher_wilks_curve(2, 2, samples=5000, seed=51, max_rank=1) == curve[:2]


def observations(amplitude, tau=130, c=1.7, steps=(10, 40, 90, 160, 300, 700, 1400)):
    return [(step, amplitude / (1 + (tau / step) ** c)) for step in steps]


def test_log_logistic_recovers_model_and_flags_extrapolation():
    pytest.importorskip("scipy")
    fit = fit_log_logistic(reversed(observations(4100)))
    assert (fit.bits_inf, fit.tau, fit.c) == pytest.approx((4100, 130, 1.7), rel=1e-6)
    assert fit.rmse_bits < 1e-4 and fit.warnings == ()
    assert fit.bits_at(0) == 0
    assert fit.bits_at(130) == pytest.approx(2050)
    assert fit.bits_at(10**100) == pytest.approx(4100)
    assert fit_log_logistic(observations(1000, tau=7000)).warnings


@pytest.mark.parametrize("series, message", [
    ([(1, 1), (2, 2), (3, 3)], "four distinct"),
    ([(1, 1), (2, 2), (3, 3), (3, 4)], "duplicates"),
    ([(1, 1), (2, 1), (3, 1), (4, 1)], "measurable rise"),
    ([(0, 0), (1, 1), (2, 2), (3, 3)], "steps"),
])
def test_fit_rejects_invalid_observations(series, message):
    with pytest.raises(ValueError, match=message):
        fit_log_logistic(series)


def test_calibrated_multi_matrix_curve_reports_joint_gain_and_sparse_ranks(tmp_path):
    pytest.importorskip("scipy")
    rows = [{"rank": r, "steps": step, "bits": bits} for r, amplitude in [(1, 40), (4, 210), (8, 360)]
            for step, bits in observations(amplitude)]
    runs = read_calibration_jsonl(jsonl(tmp_path, rows))
    curve = capacity_curve([(8, 10), (10, 8)], max_rank=4, calibration=runs)
    assert [p.rank for p in curve] == [0, 1, 4]
    assert curve[-1].capacity_bits == pytest.approx(210)
    assert curve[-1].additive_bits == pytest.approx(2 * fisher_wilks_curve(8, 10)[4])
    assert curve[-1].joint_to_additive_ratio > 1
    result = recommend_rank(200, curve)
    assert result.recommended_rank == 4
    assert any("smaller ranks were not calibrated" in text for text in result.warnings)
    with pytest.raises(ValueError, match="not evaluated"):
        recommend_rank(200, curve, check_rank=2)
    with pytest.raises(ValueError, match="joint calibration"):
        capacity_curve([(8, 10), (8, 10)])
    with pytest.raises(ValueError, match="calibration rank 8"):
        capacity_curve([(7, 10)], calibration=runs)


def test_sizing_boundary_zero_data_and_under_vs_over_capacity():
    curve = [CapacityPoint(0, 0, 0), CapacityPoint(1, 48, 48),
             CapacityPoint(2, 95, 95), CapacityPoint(3, 240, 240)]
    result = recommend_rank(100, curve)
    assert (result.recommended_rank, result.target_bits, result.status) == (2, 95, "meets_target")
    under = recommend_rank(100, curve, check_rank=1)
    assert under.recommended_rank == 2 and under.status == "under_capacity"
    assert any("47 bits" in text for text in under.warnings)
    over = recommend_rank(100, curve, check_rank=3)
    assert over.recommended_rank == 2 and over.status == "over_capacity"
    assert any("Check held-out loss" in text for text in over.warnings)
    assert recommend_rank(100, curve, check_rank=3, overcapacity_ratio=3).status == "meets_target"
    unreachable = recommend_rank(300, curve)
    assert unreachable.recommended_rank is None and unreachable.assessed_rank == 3
    assert unreachable.status == "under_capacity"
    assert recommend_rank(0, curve).recommended_rank == 0
    assert recommend_rank(10, curve).status == "over_capacity"
    assert recommend_rank(100, curve, target=1).recommended_rank == 3
    dip = recommend_rank(100, [*curve, CapacityPoint(4, 100, 100)])
    assert any("Capacity decreases" in text for text in dip.warnings)
    with pytest.raises(ValueError, match="target fraction"):
        recommend_rank(100, curve, target=1.1)


def test_layout_chooses_fewest_weights_not_lowest_rank():
    q = TargetModule("q_proj", 8, 8, 2)
    v = TargetModule("v_proj", 4, 8, 2)
    # 95 / 0.5 = 190 weights. Joint rank 4 costs 224; q-only rank 6 costs 192.
    plan = recommend_layout(100, [(q, v), (q,)], capacity_bits_per_param=0.5, weight_bits=8)
    assert (plan.minimum_parameters, plan.minimum_parameter_bits) == (190, 1520)
    best = plan.recommended_layout
    assert best.target_modules == (q,)
    assert (best.rank, best.trainable_parameters, best.parameter_bits) == (6, 192, 1536)
    assert best.capacity_bits == 96 and plan.status == "meets_target"

    # A rank cap changes the choice. Assessing rank 1 must not change it again.
    capped = recommend_layout(100, [(q, v), (q,)], capacity_bits_per_param=0.5, max_rank=4, check_rank=1)
    assert capped.recommended_layout.target_modules == (q, v)
    assert capped.recommended_layout.rank == 4
    assert capped.recommended_layout.parameter_bits == 224 * 16
    assert (capped.assessed_layout.parameter_bits, capped.assessed_layout.capacity_bits) == (56 * 16, 28)
    assert capped.status == "under_capacity" and "67 bits" in capped.warnings[0]


def test_layout_exact_decimal_ceiling_and_large_integer_cost():
    # Binary float division gives 4.2 / 0.7 = 6.000000000000001.
    modules = [(TargetModule("k_proj", 2, 4),)]
    exact = recommend_layout(4.2, modules, capacity_bits_per_param=0.7, target=1)
    assert exact.minimum_parameters == 6 and exact.recommended_layout.rank == 1
    assert exact.status == "meets_target"
    above = recommend_layout(math.nextafter(4.2, math.inf), modules, capacity_bits_per_param=0.7, target=1)
    assert above.minimum_parameters == 7 and above.recommended_layout.rank == 2

    # This target is slightly above 0.2, even though it rounds to 0.2 as a float.
    short = recommend_layout(0.6666666666666667, [(TargetModule("v", 1, 1),)],
                             capacity_bits_per_param=0.1, target=0.3)
    assert short.minimum_parameters == 3 and short.recommended_layout is None
    assert short.status == "under_capacity"

    count = 2**53 + 1
    large = recommend_layout(1, [(TargetModule("v", 1, 2, count),)], capacity_bits_per_param=1)
    assert large.recommended_layout.parameter_bits == 3 * count * 16
    assert large.status == "over_capacity" and "held-out" in large.warnings[0]


def test_layout_zero_unreachable_and_ties():
    wide = (TargetModule("q", 2, 6),)
    narrow = (TargetModule("v", 2, 2),)
    tied = recommend_layout(8, [narrow, wide], target=1, capacity_bits_per_param=1)
    assert tied.recommended_layout.target_modules == wide and tied.recommended_layout.rank == 1
    zero = recommend_layout(0, [wide], capacity_bits_per_param=1, check_rank=1)
    assert zero.recommended_layout.rank == zero.recommended_layout.parameter_bits == 0
    assert zero.status == "over_capacity"
    short = recommend_layout(20, [narrow, wide], capacity_bits_per_param=1, max_rank=8)
    assert short.recommended_layout is None and short.status == "under_capacity"
    assert short.assessed_layout.target_modules == wide
    assert short.assessed_layout.rank == 2 and short.assessed_layout.capacity_bits == 16


@pytest.mark.parametrize("option, value", [
    ("capacity_bits_per_param", 0), ("capacity_bits_per_param", math.nan),
    ("weight_bits", True), ("weight_bits", 1.5), ("max_rank", 0), ("check_rank", 3),
    ("target", 1.1), ("overcapacity_ratio", 0.5),
])
def test_layout_invalid_options(option, value):
    options = {"capacity_bits_per_param": 1, option: value}
    with pytest.raises(ValueError):
        recommend_layout(10, [(TargetModule("q", 2, 6),)], **options)


def test_layout_rejects_empty_or_ambiguous_targets():
    q = TargetModule("q", 2, 2)
    for layouts in ([], [()], [(q, q)]):
        with pytest.raises(ValueError, match="layout"):
            recommend_layout(8, layouts, capacity_bits_per_param=1)
    with pytest.raises(ValueError, match="count"):
        TargetModule("k", 8, 4, -1)


def test_cli_trace_selects_named_layout(tmp_path, capsys):
    path = jsonl(tmp_path, [{"nlls": [math.log(2), math.log(4)]}, {"nlls": [math.log(2)]}])
    args = ["size-lora", "--offline", str(path), "--layout", "q=4x4:2", "--layout", "q=4x4,v=2x2",
            "--capacity-bits-per-param", "0.125", "--target", "1", "--weight-bits", "8"]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["dataset"] == {"bits": 4, "supervised_tokens": 3, "bits_per_token": 4 / 3}
    assert result["recommended_rank"] == 2 and result["status"] == "meets_target"
    assert result["recommended_layout"]["target_modules"] == [{"name": "q", "rows": 4, "columns": 4, "count": 2}]
    assert result["recommended_layout"]["parameter_bits"] == result["minimum_parameter_bits"] == 256
    assert result["assessed_capacity_bits"] == 4


@pytest.mark.parametrize("args, message", [
    (["--layout", "q=4x4"], "--capacity-bits-per-param"),
    (["--layout", "q=4x4,q=4x4", "--capacity-bits-per-param", "1"], "duplicate"),
    (["--layout", "q=4x0"], "ROWSxCOLS"),
    (["--layout", "4x8"], "NAME="),
    (["--matrix", "4x4", "--capacity-bits-per-param", "1"], "--layout"),
    (["--matrix", "4x4", "--weight-bits", "0"], "weight_bits"),
    (["--layout", "q=4x4", "--calibration", "unused", "--capacity-bits-per-param", "1"], "--calibration"),
])
def test_cli_layout_errors(tmp_path, capsys, args, message):
    path = jsonl(tmp_path, [{"nlls": [1]}])
    with pytest.raises(SystemExit, match="2"):
        main(["size-lora", "--offline", str(path), *args])
    assert message in capsys.readouterr().err


def test_cli_offline_entry_point_and_unreachable_rank(tmp_path):
    path = jsonl(tmp_path, [{"loss": 20, "num_tokens": 5}])
    command = [sys.executable, "-m", "selfforge", "size-lora", "--offline", str(path),
               "--matrix", "8x12", "--loss-unit", "bits", "--max-rank", "2"]
    proc = subprocess.run(command, check=True, capture_output=True, text=True)
    result = json.loads(proc.stdout)
    assert result["dataset"] == {"bits": 100, "supervised_tokens": 5, "bits_per_token": 20}
    assert result["recommended_rank"] is None and result["status"] == "under_capacity"
    assert result["capacity_curve"][-1]["rank"] == 2
    assert result["capacity_curve"][-1]["parameter_bits"] == 2 * (8 + 12) * 16


def test_cli_empirical_and_invalid_combinations(tmp_path, capsys):
    pytest.importorskip("scipy")
    dataset = jsonl(tmp_path, [{"nlls": [100]}])
    calibration = jsonl(tmp_path, [{"rank": 2, "steps": step, "bits": bits}
                                 for step, bits in observations(200)], "calibration.jsonl")
    args = ["size-lora", "--offline", str(dataset), "--matrix", "8x10:2", "--calibration", str(calibration)]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["recommended_rank"] == 2 and result["capacity_method"] == "joint_empirical"
    assert result["capacity_curve"][-1]["joint_to_additive_ratio"] > 1
    assert result["capacity_curve"][-1]["trainable_parameters"] == 2 * 2 * (8 + 10)
    with pytest.raises(SystemExit, match="2"):
        main([*args, "--model", "unexpected"])
    assert "require --dataset" in capsys.readouterr().err


def test_cli_live_uses_local_model(tmp_path, tiny_hf_model, capsys):
    model, tokenizer = tiny_hf_model
    model_dir = tmp_path / "model"
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    dataset = jsonl(tmp_path, [{"prompt": "a", "target": "b c"}])
    assert main(["size-lora", "--dataset", str(dataset), "--model", str(model_dir), "--matrix", "8x8"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["dataset"]["supervised_tokens"] == 2
    assert result["dataset"]["bits"] == pytest.approx(score_live_jsonl(dataset, model, tokenizer).bits)
    assert result["recommended_rank"] == 1

    assert main(["size-lora", "--dataset", str(dataset), "--model", str(model_dir),
                 "--layout", "attn.c_attn=8x24", "--capacity-bits-per-param", "0.25"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dataset"] == result["dataset"]
    assert plan["recommended_layout"]["parameter_bits"] == 32 * 16
