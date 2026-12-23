"""role_lora.py manifest and verify, from the command line, on adapters that PEFT itself saved. CPU, no downloads."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

CLI = Path(__file__).resolve().parents[1] / "scripts" / "role_lora.py"
TOKENS = torch.tensor([[1, 2, 3, 4]])
WEIGHTS = "adapter_model.safetensors"


def role_lora(cwd, *args):
    done = subprocess.run([sys.executable, str(CLI), *args], cwd=cwd, capture_output=True, text=True, timeout=120)
    return done.returncode, done.stdout + done.stderr


def train(folder, base, seed):
    """An adapter with weights of its own, as a training run leaves it. Returns its logits."""
    torch.manual_seed(seed)
    model = peft.get_peft_model(transformers.AutoModelForCausalLM.from_pretrained(base),
                                peft.LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if "lora_B" in name:
                weight.normal_()
    model.save_pretrained(folder)
    return logits(model)


def logits(model):
    with torch.no_grad():
        return model.eval()(TOKENS).logits


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # a model this small takes minutes on many cores of a busy host
    root = tmp_path_factory.mktemp("trained")
    config = transformers.LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
                                      num_attention_heads=2, num_key_value_heads=2)
    transformers.LlamaForCausalLM(config).save_pretrained(root / "base")
    yield root, {role: train(root / "runs" / role, root / "base", seed) for seed, role in enumerate(("triage", "sentinel"))}
    torch.set_num_threads(threads)


@pytest.fixture
def served(trained, tmp_path):
    """A folder with both adapters and a manifest that names them by relative path."""
    root, _ = trained
    shutil.copytree(root / "runs", tmp_path / "runs")
    code, said = role_lora(tmp_path, "manifest", "--base", str(root / "base"), "--adapter", "triage=runs/triage",
                           "--adapter", "sentinel=runs/sentinel", "--out", "roles.json")
    assert code == 0, said
    return tmp_path


def test_the_listed_files_are_all_that_peft_needs(trained, served):
    """Otherwise a file that verify does not look at could change the answers."""
    root, expected = trained
    code, said = role_lora(served, "verify", "--manifest", "roles.json")
    assert code == 0 and "2 adapters match" in said, said
    for role, adapter in json.loads((served / "roles.json").read_text())["adapters"].items():
        alone = served / "alone" / role
        alone.mkdir(parents=True)
        for name in adapter["files"]:
            shutil.copy(served / adapter["path"] / name, alone)
        model = peft.PeftModel.from_pretrained(transformers.AutoModelForCausalLM.from_pretrained(root / "base"), alone)
        assert torch.equal(logits(model), expected[role]), role


def swap_roles(root, runs):
    (runs / "triage" / WEIGHTS).rename(runs / "spare")
    (runs / "sentinel" / WEIGHTS).rename(runs / "triage" / WEIGHTS)
    (runs / "spare").rename(runs / "sentinel" / WEIGHTS)


def train_again(root, runs):
    train(runs / "triage", root / "base", seed=7)


def stop_the_copy(root, runs):
    data = (runs / "triage" / WEIGHTS).read_bytes()
    (runs / "triage" / WEIGHTS).write_bytes(data[:-8])


def change_the_scale(root, runs):
    path = runs / "triage" / "adapter_config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"lora_alpha": 64}))


def lose_the_weights(root, runs):
    (runs / "sentinel" / WEIGHTS).unlink()


@pytest.mark.parametrize("damage, named", [
    (swap_roles, {f"runs/triage/{WEIGHTS} has changed", f"runs/sentinel/{WEIGHTS} has changed"}),
    (train_again, {f"runs/triage/{WEIGHTS} has changed"}),
    (stop_the_copy, {f"runs/triage/{WEIGHTS} has changed"}),
    (change_the_scale, {"runs/triage/adapter_config.json has changed"}),
    (lose_the_weights, {f"runs/sentinel/{WEIGHTS} is missing"}),
])
def test_every_kind_of_damage_is_refused_by_name(trained, served, damage, named):
    damage(trained[0], served / "runs")
    code, said = role_lora(served, "verify", "--manifest", "roles.json")
    assert code == 44, said
    found = {part.split(": ")[-1].strip() for part in said.split(";")}
    assert found == named


def test_relative_paths_do_not_pass_from_another_folder(served):
    (served / "elsewhere").mkdir()
    code, said = role_lora(served / "elsewhere", "verify", "--manifest", "../roles.json")
    assert code == 44 and said.count("is missing") == 4, said
