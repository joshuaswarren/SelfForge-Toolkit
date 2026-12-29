"""SID-1 TI/TO + Dr. GRPO watchdog tests (workbook #81)."""
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import sid1_rlvr_guards as sid1


@dataclass
class _Rollout:
    prompt_ids: list[int] | None = None
    gen_ids: list[int] | None = None
    labels: torch.Tensor | None = None
    train_logits: torch.Tensor | None = None
    logits: torch.Tensor | None = None


class TestTito:
    def test_labels_from_ids_only_no_retokenize(self):
        p, g = [1, 2, 3], [40, 41, 42]
        labels = sid1.labels_for_continuation_training(p, g)
        # Aligned with the ids. The losses shift: logits[:, :-1] against labels[:, 1:].
        assert labels == [-100, -100, -100, 40, 41, 42]

    def test_train_label_positions_counts_what_the_loss_can_train(self):
        def count(prompt, gen):
            return sid1.validate_policy_rollout_tito(
                _Rollout(prompt_ids=prompt, gen_ids=gen))["train_label_positions"]
        assert count([1, 2, 3], [40, 41, 42]) == 3
        assert count([], [40, 41, 42]) == 2  # nothing comes before the first id to predict it

    def test_roundtrip_drift_raises(self):
        stored = [10, 11, 12]
        bad = [10, 99, 12]
        with pytest.raises(sid1.TitoIntegrityError):
            sid1.assert_tito_continuation_exact(stored, bad)

    def test_multi_turn_tool_rollout_trains_on_sampled_ids(self):
        """Simulate tool-turn ids vs chat-template round-trip mismatch."""
        prompt = [100, 101]
        tool_turn = [200, 201, 202]
        sid1.assert_tito_continuation_exact(tool_turn, list(tool_turn))
        roundtrip = [200, 201, 999]  # parse(B) + apply_chat_template drift
        with pytest.raises(sid1.TitoIntegrityError):
            sid1.assert_tito_continuation_exact(tool_turn, roundtrip)
        r = _Rollout(prompt_ids=prompt, gen_ids=tool_turn)
        meta = sid1.validate_policy_rollout_tito(r)
        assert meta["gen_len"] == 3
        wrong_labels = torch.tensor([0] * 10)
        with pytest.raises(sid1.TitoIntegrityError):
            sid1.validate_policy_rollout_tito(r, labels=wrong_labels)

    def test_missing_ids_refused(self):
        with pytest.raises(sid1.TitoIntegrityError):
            sid1.validate_policy_rollout_tito(_Rollout(prompt_ids=[1], gen_ids=None))


class TestDrGrpo:
    def test_dr_grpo_mean_only_not_std(self):
        rewards = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        adv, flat = sid1.dr_grpo_advantages(rewards)
        assert not flat.any()
        assert adv[0, 0].item() == pytest.approx(-0.5)
        assert adv[0, 2].item() == pytest.approx(0.5)

    def test_watchdog_logs_corr_and_oov(self):
        advantages = torch.tensor([-1.0, -0.5, 0.5, 1.0])
        lengths = torch.tensor([100.0, 80.0, 20.0, 10.0])
        logits = torch.zeros(4, 8)
        logits[:, 7] = 5.0  # unallocated tail index
        wd = sid1.dr_grpo_step_watchdog(
            advantages,
            lengths,
            logits,
            valid_vocab_size=7,
            length_penalty_coef=0.1,
            corr_alert=0.0,
        )
        assert wd["corr_advantage_length"] < 0
        assert wd["oov_logit_mass_mean"] > 0.1
        assert "negative_corr_advantage_length" in wd["alerts"]
        assert wd["advantages_adjusted"].shape == (4,)

    def test_soft_penalty_reduces_long_negative_adv(self):
        advantages = torch.tensor([-1.0, -0.2])
        lengths = torch.tensor([50.0, 10.0])
        adj = sid1.soft_length_penalty(advantages, lengths, coef=0.5)
        assert adj[0] < advantages[0]


class TestHybridSwa:
    def test_terminal_layer_pinned_global(self):
        cfg = sid1.HybridSwaConfig(pin_terminal_global_layer=True)
        modes = sid1.attention_modes_for_stack(8, cfg)
        assert modes[-1] == "global"
        assert modes.count("global") >= 2

    def test_3l2g_repeats_sssgg_period(self):
        cfg = sid1.HybridSwaConfig(pin_terminal_global_layer=True)
        assert sid1.attention_modes_for_stack(5, cfg) == [
            "swa",
            "swa",
            "swa",
            "global",
            "global",
        ]
        assert sid1.attention_modes_for_stack(10, cfg) == [
            "swa",
            "swa",
            "swa",
            "global",
            "global",
            "swa",
            "swa",
            "swa",
            "global",
            "global",
        ]

    def test_rollout_logits_tensor_no_or_truthiness(self):
        r = _Rollout(train_logits=torch.zeros(2, 4))
        assert sid1.rollout_logits_tensor(r) is r.train_logits
        r2 = _Rollout(train_logits=torch.zeros(2, 4), logits=torch.ones(2, 4))
        assert sid1.rollout_logits_tensor(r2) is r2.train_logits

    def test_stack_rollout_pads_oov_with_neg_inf(self):
        lg = torch.randn(3, 500)
        rollouts = [_Rollout(train_logits=lg)]
        stacked = sid1.stack_rollout_last_logits(rollouts, valid_vocab_size=1000)
        assert stacked is not None
        assert stacked.shape == (1, 1001)
        tail = stacked[0, 500:]
        assert (tail == float("-inf")).all()
        oov = sid1.oov_logit_mass(stacked, valid_vocab_size=1000).item()
        assert oov < 1e-6


class TestHybridSwaConfigFailsClosed:
    """WB #335: a hybrid SWA dict that cannot be applied must not load."""

    def test_example_yaml_loads(self):
        import yaml

        raw = yaml.safe_load(
            (Path(__file__).resolve().parent.parent / "configs"
             / "hybrid-swa-3l2g.example.yaml").read_text())
        cfg = sid1.hybrid_swa_from_dict(raw["hybrid_swa"])
        assert cfg == sid1.HybridSwaConfig("3L2G", 1024, True)

    def test_none_and_empty_mean_no_hybrid(self):
        assert sid1.hybrid_swa_from_dict(None) is None
        assert sid1.hybrid_swa_from_dict({}) is None

    def test_misspelled_key_is_refused_not_defaulted(self):
        with pytest.raises(ValueError, match="swa_windw"):
            sid1.hybrid_swa_from_dict({"swa_windw": 256})

    @pytest.mark.parametrize("window", [0, -1, -1024, 1.5, "1024", True, None])
    def test_window_must_be_a_positive_int(self, window):
        with pytest.raises(ValueError, match="swa_window"):
            sid1.hybrid_swa_from_dict({"swa_window": window})

    @pytest.mark.parametrize("pin", ["false", "true", 0, 1, None])
    def test_pin_flag_must_be_a_real_bool(self, pin):
        # bool("false") is True: the string would silently pin the layer.
        with pytest.raises(ValueError, match="pin_terminal_global_layer"):
            sid1.hybrid_swa_from_dict({"pin_terminal_global_layer": pin})

    @pytest.mark.parametrize("pattern", ["2L3G", "3l2g", "", 32, None])
    def test_unsupported_pattern_is_refused_at_load(self, pattern):
        with pytest.raises(ValueError, match="unsupported hybrid pattern"):
            sid1.hybrid_swa_from_dict({"pattern": pattern})

    def test_not_a_mapping_is_refused(self):
        with pytest.raises(ValueError, match="mapping"):
            sid1.hybrid_swa_from_dict(["3L2G"])

    def test_modes_refuse_a_bad_window_on_a_hand_built_config(self):
        with pytest.raises(ValueError, match="swa_window"):
            sid1.attention_modes_for_stack(5, sid1.HybridSwaConfig(swa_window=0))

    def test_unpinned_short_stack_has_no_global_layer(self):
        cfg = sid1.HybridSwaConfig(pin_terminal_global_layer=False)
        assert sid1.attention_modes_for_stack(3, cfg) == ["swa"] * 3
        assert sid1.attention_modes_for_stack(4, cfg)[-1] == "global"
