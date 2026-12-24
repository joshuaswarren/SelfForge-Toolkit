"""Stop WB #330, #331, #333 and #338 at every point they can stop at, one at a time, and look at what is left.

The other tests of these modules break one chosen thing. These count the points first, then fail at each: every file
call of a graft, of the cache check and of an ESC save, and every start and end of a module's forward. Nothing is
random and nothing waits, so a failure names its point and comes back on the next run.

A *file call* fails in one of two ways. ``error`` is an ``OSError`` instead of the call. ``interrupt`` is the call done
and then a Ctrl-C, which is where Python delivers one that arrives during it. A power cut is neither.
"""
import contextlib
import copy
import errno
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("gguf")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import esc_skip as es  # noqa: E402
import gen7_qwen4 as qwen  # noqa: E402
import gguf_delta_graft as graft  # noqa: E402
import nested_moe as nm  # noqa: E402
from gen7_dryrun import load_config  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from test_esc_skip import LoopedLM, Nested, ids_for, randomize  # noqa: E402
from test_gguf_delta_graft import BLK40, sha, write_model  # noqa: E402
from test_nested_moe import E, batch, loss_fn, some_pools, tiny  # noqa: E402

CFG = load_config(ROOT / "configs/gen7-selfforge-35b.yaml")["qwen4_lora"]
FILE_CALLS = ("open", "stat", "lstat", "fstat", "statvfs", "scandir", "readlink", "mkdir", "fchmod", "fsync", "link",
              "symlink", "replace", "unlink")


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    """Thousands of tiny forwards: on a busy machine the threads of each would wait for one another."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


class Died(RuntimeError):
    """The injected failure of a forward or a backward."""


@contextlib.contextmanager
def file_calls(at=None, how="error"):
    """Fail the file call number ``at`` made through ``os``. Yields the list of the calls made."""
    made, real = [], {name: getattr(os, name) for name in FILE_CALLS}

    def through(name):
        def call(*args, **kwargs):
            number = len(made)
            made.append(" ".join([name, *(Path(a).name for a in args if isinstance(a, (str, Path)))]))
            if number == at and how == "error":
                raise OSError(errno.EIO, "injected")
            result = real[name](*args, **kwargs)
            if number == at:
                raise KeyboardInterrupt
            return result
        return call

    try:
        for name in FILE_CALLS:
            setattr(os, name, through(name))
        yield made
    finally:
        for name in FILE_CALLS:
            setattr(os, name, real[name])


@contextlib.contextmanager
def forwards(model, at=None, deep=2):
    """Fail at the ``at``-th start or end of a module's forward. Yields the list of the points passed. ``deep`` leaves
    out what is more than that many levels below a layer."""
    passed, handles = [], []

    def point(label):
        def hook(*_):
            passed.append(label)
            if len(passed) - 1 == at:
                raise Died(label)
        return hook

    for name, module in model.named_modules():
        if name.partition("layers.")[2].count(".") <= deep:
            handles += [module.register_forward_pre_hook(point(f"before {name or 'the model'}")),
                        module.register_forward_hook(point(f"after {name or 'the model'}"))]
    try:
        yield passed
    finally:
        for handle in handles:
            handle.remove()


# ---- WB #338: the graft and the cache check ------------------------------------------------------------------------

@pytest.fixture
def blk40(tmp_path):
    """The old file, the new file and the patch between them, as bytes, and a directory to graft in."""
    old, new, patch = tmp_path / "old.gguf", tmp_path / "new.gguf", tmp_path / "blk40.gguf"
    write_model(old)
    write_model(new, dict.fromkeys(BLK40, 1))
    graft.make_patch(old, new, patch)
    return old.read_bytes(), new.read_bytes(), patch, tmp_path / "models"


@pytest.mark.parametrize("keep_backup", [False, True])
@pytest.mark.parametrize("how", ["error", "interrupt"])
def test_a_graft_that_stops_at_any_file_call_loses_no_file_and_can_be_run_again(blk40, how, keep_backup):
    old, new, patch, directory = blk40
    target = directory / "model.gguf"
    backup = Path(f"{target}{graft.BACKUP_SUFFIX}")

    def run(at):
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir()
        target.write_bytes(old)
        with file_calls(at, how) as made:
            try:
                status = graft.graft(target, patch, keep_backup=keep_backup, log=lambda _: None)["status"]
            except (OSError, KeyboardInterrupt, graft.Refused, graft.BadInput):
                status = "stopped"
        return made, status

    calls, status = run(None)
    assert status == "grafted" and any(c.startswith("replace") and c.endswith(" model.gguf") for c in calls)
    for at, call in enumerate(calls):
        _, status = run(at)
        now = target.read_bytes()
        assert now in (old, new), f"{call}: the target is neither file"
        assert status == "stopped" or now == new, f"{call}: says {status}"
        if keep_backup:
            assert now == old or (backup.is_file() and backup.read_bytes() == old), f"{call}: the old file is gone"
        graft.graft(target, patch, keep_backup=keep_backup, log=lambda _: None)
        assert target.read_bytes() == new, f"{call}: the next graft did not finish"
        assert not [p.name for p in directory.iterdir() if p.name.endswith(".tmp")], call


@pytest.mark.parametrize("evidence", ["manifest", "release", "date"])
def test_no_failed_file_call_lets_the_check_pass_a_file_from_before_7_december(blk40, tmp_path, monkeypatch, capsys, evidence):
    """In the layout of the hub: a snapshot of links to blobs. A check that skips what it cannot read would pass it."""
    old, new, patch, _ = blk40
    blobs, snapshot = tmp_path / "hub/blobs", tmp_path / "hub/snapshots/0/UD-Q4_K_XL"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    (snapshot / "model.gguf").symlink_to(blobs / "model")
    table = tmp_path / "release.json"
    table.write_text(json.dumps({
        "schema": graft.RELEASE_SCHEMA, "repo": "unsloth/Qwen4-35B-A3B-GGUF", "old_revision": "0" * 40,
        "new_revision": "1" * 40, "select": ["blk.40.*"], "files": [
            {"path": "UD-Q4_K_XL/model.gguf", "size": len(old), "old_sha256": sha(tmp_path / "old.gguf"),
             "new_sha256": sha(tmp_path / "new.gguf")}]}))
    how = {"manifest": ["--manifest", f"{patch}.json"], "release": ["--release-file", str(table)], "date": ["--date-only"]}
    argv = ["check", *how[evidence], str(tmp_path / "hub/snapshots")]
    cutoff = graft.parse_cutoff(graft.DEFAULT_CUTOFF)

    def put(content, written):
        (blobs / "model").write_bytes(content)
        os.utime(blobs / "model", (written, written))

    put(new, cutoff + 1)
    assert graft.main(argv) == 0
    put(old, cutoff - 1)
    with file_calls() as calls:
        assert graft.main(argv) == 1
    assert "stat model.gguf" in calls
    for at, call in enumerate(calls):
        with file_calls(at):
            try:
                status = graft.main(argv)
            except OSError:
                status = 1
        assert status != 0, f"passed when this failed: {call}"
    capsys.readouterr()


# ---- WB #330: the Embedding Skip Connections -----------------------------------------------------------------------

def served_below(call, want, where):
    """A call below the attached model gives its own answer, or it is refused once because two lookups cannot be told
    apart (test_esc_stray_lookups.py) and then gives it. It never gives the answer of another prompt."""
    try:
        got = call()
    except es.Refused as error:
        assert "cannot be told apart" in str(error), where
        got = call()
    assert torch.equal(got, want), where


@pytest.mark.parametrize("entry", ["the attached model", "the decoder inside"])
def test_no_forward_that_died_leaves_its_prompt_in_the_next_one(entry):
    outer = Nested().double()
    esc = es.attach(outer).double()
    randomize(esc)
    ids = ids_for(outer.model)
    other = torch.flip(ids, dims=(1,))
    dies = outer if entry == "the attached model" else outer.model
    with torch.no_grad():
        want = outer(input_ids=ids).logits
        assert not torch.allclose(want, outer(input_ids=other).logits)
        with forwards(outer) as points:
            dies(input_ids=other)
        assert {"after model.embed_tokens", "before model.layers.0", "after model.layers.4"} <= set(points)
        for at, point in enumerate(points):
            with forwards(outer, at), pytest.raises(Died):
                dies(input_ids=other)
            assert torch.equal(outer(input_ids=ids).logits, want), f"died {point}"
            with forwards(outer, at), pytest.raises(Died):
                dies(input_ids=other)
            served_below(lambda: outer.model(input_ids=ids).logits, want, f"died {point}")


def test_a_qwen4_call_below_the_model_after_one_that_died_before_its_first_layer():
    """Between the embedding and layer 0, Qwen4 makes its masks and rotary tables. A forward that dies there has looked
    its prompt up and run no layer."""
    model = tiny("qwen4_moe")
    randomize(es.attach(model))
    ids, other = batch()[0]["input_ids"], batch(3)[0]["input_ids"]
    want = model.model(input_ids=ids).last_hidden_state
    assert not torch.equal(want, model.model(input_ids=other).last_hidden_state)
    with forwards(model, deep=0) as points:
        model.model(input_ids=other)
    early = points[:points.index("before model.layers.0") + 1]
    assert "after model.rotary_emb" in early
    for at, point in enumerate(early):
        with forwards(model, at, deep=0), pytest.raises(Died):
            model.model(input_ids=other)
        served_below(lambda: model.model(input_ids=ids).last_hidden_state, want, f"died {point}")


@pytest.mark.parametrize("how", ["error", "interrupt"])
def test_an_esc_save_that_stops_at_any_file_call_reads_as_the_old_one_or_the_new_one_or_not_at_all(tmp_path, how):
    ids, saves = ids_for(LoopedLM()), []
    for seed, eps in ((1, 1e-6), (2, 0.5)):
        model = LoopedLM()
        esc = es.attach(model, eps=eps)
        randomize(esc, seed=seed)
        saves.append((esc, model(input_ids=ids).logits))
    (first, before), (second, after) = saves
    assert not torch.equal(before, after)

    def run(at):
        shutil.rmtree(tmp_path / "esc", ignore_errors=True)
        first.save(tmp_path / "esc")
        with file_calls(at, how) as made, contextlib.suppress(OSError, KeyboardInterrupt):
            second.save(tmp_path / "esc")
        model = LoopedLM()
        try:
            es.load(model, tmp_path / "esc")
        except es.Refused as error:
            assert es.attached(model) is None and "from different saves" in str(error)
            return made, None
        return made, model(input_ids=ids).logits

    calls, _ = run(None)
    mixed = 0
    for at, call in enumerate(calls):
        _, read = run(at)
        mixed += read is None
        assert read is None or torch.equal(read, before) or torch.equal(read, after), f"half of each after: {call}"
    assert mixed  # a stop between the two files was among them
    second.save(tmp_path / "esc")
    es.load(LoopedLM(), tmp_path / "esc")


def test_the_same_esc_saved_again_gives_the_same_bytes(tmp_path):
    esc = es.attach(LoopedLM())
    randomize(esc)
    saves = {(esc.save(tmp_path / str(at)) / "esc_model.safetensors").read_bytes() for at in range(16)}
    assert len(saves) == 1


def test_an_esc_from_before_the_eps_was_in_the_weights_file_still_loads(tmp_path):
    model = LoopedLM()
    esc = es.attach(model, eps=0.5)
    randomize(esc)
    want = model(input_ids=ids_for(model)).logits
    weights = esc.save(tmp_path / "esc") / "esc_model.safetensors"
    save_file(load_file(str(weights)), str(weights), metadata={"format": "pt"})
    fresh = LoopedLM()
    es.load(fresh, tmp_path / "esc")
    assert torch.equal(fresh(input_ids=ids_for(fresh)).logits, want)


# ---- WB #333: Nested-MoE -------------------------------------------------------------------------------------------

def _attached(model):
    """Everything a budget or a mask puts on a model for a while."""
    return ([(name, len(m._forward_pre_hooks), len(m._forward_hooks), "forward" in m.__dict__, getattr(m, "num_experts", None))
             for name, m in model.named_modules()],
            [(name, id(p), len(p._backward_hooks or ())) for name, p in model.named_parameters()])


@pytest.mark.parametrize("what", ["collect_stats", "paired_backward"])
def test_a_nested_moe_pass_that_dies_anywhere_leaves_the_whole_router_and_says_if_it_left_a_gradient(what):
    model, (inputs, masks) = tiny("qwen4_moe"), batch()
    large = some_pools(model, 6)
    small = [pool[:3] for pool in large]
    run = {"collect_stats": lambda: nm.collect_stats(model, [(inputs, masks)], large),
           "paired_backward": lambda: nm.paired_backward(model, small, large, loss_fn(inputs))}[what]

    def gradient():
        return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    logits, clean = model(**inputs).logits, _attached(model)
    with forwards(model, deep=1) as points:
        run()
    whole = gradient()
    left = 0
    for at, point in enumerate(points):
        model.zero_grad()
        with forwards(model, at, deep=1), pytest.raises(Died) as died:
            run()
        assert _attached(model) == clean, point
        warned = "call zero_grad()" in " ".join(getattr(died.value, "__notes__", []))
        assert warned == bool(gradient()), point
        left += warned
    assert left == (len(points) // 2 if what == "paired_backward" else 0)  # the whole second pass
    model.zero_grad()
    assert torch.equal(model(**inputs).logits, logits)
    run()
    again = gradient()
    assert again.keys() == whole.keys() and all(torch.equal(again[name], whole[name]) for name in whole)


# ---- WB #331: one GRPO step on a policy that has all of it ---------------------------------------------------------

GROUPS = [(torch.randint(5, 30, (24, 7), generator=torch.Generator().manual_seed(seed)),
           torch.rand(3, 8, generator=torch.Generator().manual_seed(seed + 9)) > 0.4) for seed in (0, 1)]


class Run:
    """The Gen-7 LoRA, an ESC and a nested expert budget on one tiny Qwen4, with their optimizer."""

    def __init__(self, base, order):
        self.order, self.esc = order, es.attach(base)
        torch.manual_seed(0)
        self.policy = qwen.attach(base, CFG).eval()
        self.trained = {name: p for name, p in [*self.policy.named_parameters(), *self.esc.named_parameters()]
                        if p.requires_grad}
        self.optimizer = torch.optim.AdamW(self.trained.values(), lr=1e-2)

    def step(self):
        """All three efforts, from two groups of rollouts."""
        self.optimizer.zero_grad()
        for ids, passed in GROUPS:
            with nm.restrict_routing(self.policy, self.order.pools(4)):
                logp = self.policy(input_ids=ids).logits[:, :-1].float().log_softmax(-1)
                logp = logp.gather(-1, ids[:, 1:, None]).view(3, 8, -1)
                qwen.grpo_loss(CFG, "compression", logp, logp.detach(), torch.ones_like(logp, dtype=torch.bool), passed,
                               torch.zeros(3, 8, dtype=torch.long), step_tokens=[96] * 3).backward()
        self.optimizer.step()

    def state(self):
        return {name: p.detach().clone() for name, p in [*self.policy.named_parameters(), *self.esc.named_parameters()]}


@pytest.fixture(scope="module")
def order():
    return nm.order_model(tiny("qwen4_moe"), [batch(), batch(3)], (E, 4))


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[name], b[name]) for name in a)


def test_a_grpo_step_that_dies_anywhere_moves_nothing_and_can_be_taken_again(order):
    """In the forward or the backward, of the first group or the second."""
    undisturbed, run = (Run(tiny("qwen4_moe"), order) for _ in range(2))
    start = run.state()
    with forwards(undisturbed.policy, deep=0) as points:
        undisturbed.step()
    assert not _same(undisturbed.state(), start)

    for at, point in enumerate(points):
        with forwards(run.policy, at, deep=0), pytest.raises(Died):
            run.step()
        assert _same(run.state(), start) and not run.optimizer.state, point
    for name, parameter in run.trained.items():
        for group in range(len(GROUPS)):
            calls = []

            def die(_grad, calls=calls, group=group, name=name):
                calls.append(None)
                if len(calls) > group:
                    raise Died(name)

            handle = parameter.register_hook(die)
            with pytest.raises(Died):
                run.step()
            handle.remove()
            assert _same(run.state(), start) and not run.optimizer.state, f"backward of {name}, group {group}"

    run.step()
    assert _same(run.state(), undisturbed.state())


def test_a_saved_run_with_any_file_cut_short_is_refused_and_the_base_stays_as_it_was(order, tmp_path):
    trained = Run(tiny("qwen4_moe"), order)
    trained.step()
    trained.policy.save_pretrained(str(tmp_path / "lora"))
    trained.esc.save(tmp_path / "esc")
    (tmp_path / "order.json").write_text(order.to_json())
    ids, base = GROUPS[0][0], tiny("qwen4_moe")
    plain = base(input_ids=ids).logits

    def read():
        model = copy.deepcopy(base)
        try:
            read_order = nm.NestedOrder.from_json((tmp_path / "order.json").read_text(), layers=len(nm.moe_blocks(model)), experts=E)
            es.load(model, tmp_path / "esc")
            policy = qwen.load(model, CFG, tmp_path / "lora")
        except ValueError:  # es.Refused is one
            if (esc := es.attached(model)) is not None:
                esc.remove()
            assert not any("lora" in name for name, _ in model.named_parameters())
            assert torch.equal(model(input_ids=ids).logits, plain)
            return None
        with nm.restrict_routing(policy, read_order.pools(4)):
            return policy.eval()(input_ids=ids).logits

    whole = read()
    assert whole is not None and not torch.equal(whole, plain)
    files = ["order.json", "esc/esc_config.json", "esc/esc_model.safetensors", "lora/adapter_config.json",
             "lora/adapter_model.safetensors"]
    for file in files:
        content = (tmp_path / file).read_bytes()
        for size in (0, 1, 8, len(content) // 2, len(content) - 2):
            (tmp_path / file).write_bytes(content[:size])
            assert read() is None, f"{file} cut to {size} of {len(content)} bytes"
        (tmp_path / file).write_bytes(content)
    assert torch.equal(read(), whole)
