"""The custom Trainers in delight.py and full_vocab_opd.py must average accumulated batches, not sum them.

transformers divides the loss by gradient_accumulation_steps only when the model's forward takes no
loss kwargs, or when the trainer says its loss is unscaled. Current models take them, so a trainer
that returns a per-batch mean without saying so gets a gradient N times too large.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from delight import PadCollator, delight_trainer_cls
from full_vocab_opd import OPDConfig, OPDPadCollator, full_vocab_opd_trainer_cls

transformers = pytest.importorskip("transformers")
ROW = {"input_ids": [1, 5, 9, 3, 7], "attention_mask": [1] * 5, "labels": [1, 5, 9, 3, 7], "adv": 1.0}


def _model(seed):
    torch.manual_seed(seed)
    return transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
        bos_token_id=1, eos_token_id=2, pad_token_id=0))


def _delight(**kwargs):
    return delight_trainer_cls()(data_collator=PadCollator(0), **kwargs)


def _opd(**kwargs):
    return full_vocab_opd_trainer_cls()(
        opd=OPDConfig(token_chunk_size=2, vocab_tile_size=8), teacher_model=_model(1).eval(),
        data_collator=OPDPadCollator(0), **kwargs)


def _update(build, copies, accumulation, out):
    """How far one plain SGD step moves the weights, for ``copies`` of the same row."""
    model = _model(0)
    before = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
    trainer = build(model=model, train_dataset=[dict(ROW) for _ in range(copies)],
                    args=transformers.TrainingArguments(
                        output_dir=str(out), per_device_train_batch_size=1,
                        gradient_accumulation_steps=accumulation, num_train_epochs=1,
                        # SGD without clipping: AdamW and clipping would hide the scale.
                        optim="sgd", learning_rate=1.0, lr_scheduler_type="constant", max_grad_norm=0.0,
                        save_strategy="no", report_to=[], disable_tqdm=True, use_cpu=True,
                        remove_unused_columns=False))
    trainer.train()
    assert trainer.state.global_step == 1
    return torch.cat([p.detach().flatten() for p in model.parameters()]) - before


@pytest.mark.parametrize("copies", [4, 3], ids=["full-window", "short-last-window"])
@pytest.mark.parametrize("build", [_delight, _opd], ids=["delight", "opd"])
def test_accumulating_copies_of_a_row_steps_like_the_row_alone(build, copies, tmp_path):
    alone = _update(build, 1, 1, tmp_path / "alone")
    accumulated = _update(build, copies, 4, tmp_path / "accumulated")
    assert alone.norm() > 1e-3  # the row must move the weights for the ratio to mean anything
    assert float(accumulated.norm() / alone.norm()) == pytest.approx(1.0, rel=1e-3)
    assert torch.allclose(accumulated, alone, atol=1e-5)
