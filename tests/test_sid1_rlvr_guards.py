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


class TestTito:
    def test_labels_from_ids_only_no_retokenize(self):
        p, g = [1, 2, 3], [40, 41, 42]
        labels = sid1.labels_for_continuation_training(p, g)
        seq = sid1.concat_prompt_gen(p, g)
        assert labels == [-100, -100, 40, 41, 42, -100]
        for i, lab in enumerate(labels):
            if lab != -100:
                assert lab == seq[i + 1]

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
