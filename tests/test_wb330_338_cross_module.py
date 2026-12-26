"""From a stale GGUF cache to a Gen-7 step: what one part of WB #330, #331, #333 and #338 writes, the next one reads.

The parts have their own tests. Here the graft makes the cache that the GGUF trainer accepts, and the adapter that the
trainer saves is the policy that Gen-7 goes on with, beside an ESC and inside a nested expert budget.

Real: the GGUF files (small ones), the graft, both cache checks, the trainer script, PEFT and a tiny Qwen4. Unsloth is a
stand-in that loads the tiny Qwen4 and hands the script's own arguments to PEFT. So this does not show that Unsloth
names the modules of the real model in the same way.
"""
import json
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
pytest.importorskip("gguf")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]
import esc_skip as es  # noqa: E402
import gen7_qwen4 as qwen  # noqa: E402
import gguf_delta_graft as graft  # noqa: E402
import nested_moe as nm  # noqa: E402
import train_gguf_unsloth as trainer  # noqa: E402
from gen7_dryrun import load_config  # noqa: E402
from test_gguf_delta_graft import BLK40, sha, write_model  # noqa: E402
from test_nested_moe import E, batch, tiny  # noqa: E402

CFG = load_config(ROOT / "configs/gen7-selfforge-35b.yaml")["qwen4_lora"]
SHARD = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000{}-of-00002.gguf"
IDS = torch.randint(5, 30, (24, 7), generator=torch.Generator().manual_seed(0))


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A cache from before the update, the new shard 1 to graft from, and the table of published files."""
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))  # not the one of this machine
    models, upstream = tmp_path / "models", tmp_path / "upstream.gguf"
    (models / "UD-Q4_K_XL").mkdir(parents=True)
    one, two = (models / SHARD.format(n) for n in (1, 2))
    write_model(one)
    write_model(two, title="shard 2", tensors=[("output.weight", "f16", (37, 61))])
    write_model(upstream, dict.fromkeys(BLK40, 1))
    table = tmp_path / "release.json"
    table.write_text(json.dumps({
        "schema": graft.RELEASE_SCHEMA, "repo": "unsloth/Qwen4-35B-A3B-GGUF", "old_revision": "0" * 40,
        "new_revision": "1" * 40, "select": ["blk.40.*"], "files": [
            {"path": SHARD.format(1), "size": one.stat().st_size, "old_sha256": sha(one), "new_sha256": sha(upstream)},
            {"path": SHARD.format(2), "size": two.stat().st_size, "old_sha256": sha(two), "new_sha256": sha(two)}]}))
    monkeypatch.setattr(trainer, "load_release", lambda: graft.load_release(table))
    return types.SimpleNamespace(models=models, target=one, upstream=upstream, table=table)


@pytest.fixture
def unsloth(monkeypatch):
    """Unsloth, TRL and datasets with a real model and a real PEFT adapter behind them. Returns the models loaded."""
    loaded = []

    class Tokenizer:
        def apply_chat_template(self, messages, **_):
            return {"input_ids": torch.tensor([[5 + len(word) for m in messages for word in m["content"].split()]])}

        def save_pretrained(self, path):
            pass

    class FastLanguageModel:
        @staticmethod
        def from_pretrained(**_):
            loaded.append(tiny("qwen4_moe"))
            return loaded[-1], Tokenizer()

        @staticmethod
        def get_peft_model(model, *, use_gradient_checkpointing, random_state, **lora):
            torch.manual_seed(random_state)
            policy = peft.get_peft_model(model, peft.LoraConfig(task_type="CAUSAL_LM", **lora))
            policy.save_pretrained_gguf = lambda *_, **__: None
            loaded[-1] = policy
            return policy

    class SFTTrainer:
        def __init__(self, *, model, train_dataset, args, **_):
            self.model, self.rows, self.args = model, train_dataset, args

        def train(self):
            params = [p for p in self.model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(params, lr=self.args["learning_rate"])
            for _ in range(self.args["max_steps"]):
                for row in self.rows:
                    ids = torch.tensor([row["input_ids"]])
                    self.model(input_ids=ids, labels=ids).loss.backward()
                optimizer.step()
                optimizer.zero_grad()

    for name, fakes in {"unsloth": {"FastLanguageModel": FastLanguageModel}, "trl": {
            "SFTConfig": lambda **kw: kw, "SFTTrainer": SFTTrainer}, "datasets": {
            "Dataset": types.SimpleNamespace(from_list=list)}}.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**fakes))
    return loaded


def _train(cache, tmp_path, *flags):
    corpus = tmp_path / "train.jsonl"
    corpus.write_text('{"prompt": "one two three", "response": "seven eight eleven"}\n' * 2)
    return trainer.main(["--model", str(cache.models), "--corpus", str(corpus), "--out", str(tmp_path / "run"),
                         "--max-steps", "2", "--lr", "0.01", *flags])


def _logits(model):
    with torch.no_grad():
        return model.eval()(input_ids=IDS).logits


def test_a_stale_cache_becomes_a_gen7_policy(cache, unsloth, tmp_path):
    check = ["check", "--release-file", str(cache.table), str(cache.models)]
    assert graft.main(check) == 1
    assert _train(cache, tmp_path, "--lora-mode", "attention") == 1 and not unsloth

    patch = str(tmp_path / "blk40.gguf")
    assert graft.main(["make-patch", "--old", str(cache.target), "--new", str(cache.upstream), "--out", patch]) == 0
    assert graft.main(["graft", "--target", str(cache.target), "--patch", patch]) == 0
    assert graft.main(check) == 0  # with the graft's receipt beside the model
    assert _train(cache, tmp_path) == 0  # default rank-32 surgical adapter
    trained = _logits(unsloth[-1])
    assert not torch.equal(trained, _logits(tiny("qwen4_moe")))

    # Gen-7 goes on from the trainer's adapter. A zero-init ESC beside it changes nothing yet.
    base = tiny("qwen4_moe")
    frozen = {name: p.clone() for name, p in base.named_parameters()}
    order = nm.NestedOrder.from_json(nm.order_model(tiny("qwen4_moe"), [batch(), batch(3)], (E, 4)).to_json(),
                                     layers=len(nm.moe_blocks(base)), experts=E)
    esc = es.attach(base)
    policy = qwen.load(base, CFG, tmp_path / "run" / "adapter")
    assert torch.equal(_logits(policy), trained)

    # One step with all three efforts, inside the small expert budget, moves the LoRA and the ESC and nothing else.
    params = [*(p for p in policy.parameters() if p.requires_grad), *esc.parameters()]
    optimizer = torch.optim.AdamW(params, lr=0.01)
    passed = torch.arange(24).view(3, 8) % 3 > 0
    with nm.restrict_routing(policy, order.pools(4)):
        logp = policy(input_ids=IDS).logits[:, :-1].float().log_softmax(-1).gather(-1, IDS[:, 1:, None]).view(3, 8, -1)
        qwen.grpo_loss(CFG, "capability", logp, logp.detach(), torch.ones_like(logp, dtype=torch.bool), passed,
                       torch.zeros(3, 8, dtype=torch.long)).backward()
        optimizer.step()
        small = _logits(policy)
    whole = _logits(policy)
    assert not torch.equal(whole, trained) and not torch.equal(whole, small)
    now = {name.replace(".base_layer.", "."): p for name, p in policy.get_base_model().named_parameters()}
    assert all(torch.equal(now[name], p) for name, p in frozen.items())

    # What Gen-7 saves, it reads again: the same policy, in the same budget.
    policy.save_pretrained(str(tmp_path / "gen7"))
    esc.save(tmp_path / "esc")
    base = tiny("qwen4_moe")
    es.load(base, tmp_path / "esc")
    again = qwen.load(base, CFG, tmp_path / "gen7")
    with nm.restrict_routing(again, order.pools(4)):
        assert torch.equal(_logits(again), small)


def test_gen7_refuses_the_adapter_of_the_other_lora_mode(cache, unsloth, tmp_path):
    cache.target.write_bytes(cache.upstream.read_bytes())
    assert _train(cache, tmp_path, "--lora-mode", "all") == 0  # legacy attention and DeltaNet, rank 16
    with pytest.raises(ValueError, match="other settings: lora_alpha 16, r 16"):
        qwen.load(tiny("qwen4_moe"), CFG, tmp_path / "run" / "adapter")
