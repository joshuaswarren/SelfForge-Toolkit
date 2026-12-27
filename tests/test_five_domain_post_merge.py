import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import adapter_soup_lab as soup
import five_domain_recipe as recipe
import run_five_domain as run

FAMILY = 'SelfForge-30B-Dense'
BASE = recipe.MODELS[FAMILY]['model']
TARGET = 'model.language_model.layers.3.self_attn.q_proj'
KEY = 'base_model.model.' + TARGET


def dump(path, data):
    path.write_text(json.dumps(data))


@pytest.fixture
def payload(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path('out') / FAMILY
    rng = torch.Generator().manual_seed(77)
    for path, rank in [(root / 'run/adapter', 2), (Path('champ'), 3)]:
        soup.save_adapter_dir({
            KEY + '.lora_A.weight': torch.randn(rank, 9, generator=rng),
            KEY + '.lora_B.weight': torch.randn(7, rank, generator=rng),
        }, path, cfg_override=dict(peft_type='LORA', base_model_name_or_path=BASE,
                                  r=rank, lora_alpha=rank + 1, target_modules=[TARGET]))
    dump(Path('revisions.json'), {BASE: 'pin'})
    dump(root / 'manifest.json', dict(base=BASE, family=FAMILY, revision='pin', corpus_sha256='abc',
                                     logging_nan_inf_filter=False))
    dump(root / 'run/train_receipt.json', dict(family=FAMILY, model=BASE, targets=[TARGET], corpus_sha256='abc',
                                             loss=1.0, steps_completed=300, steps_target=300))
    monkeypatch.setattr(run.corpus, 'preflight', lambda path: ([], {'corpus_sha256': 'abc'}))
    monkeypatch.setattr(run, 'measure_fisher', lambda *args: {KEY: torch.arange(63).reshape(7, 9).float()})
    Path('worker.py').write_text('''import hashlib, json, sys
from pathlib import Path
mode, family = sys.argv[1:]
assert mode == 'eval'
root = Path('out') / family
weights = root / 'run/adapter/adapter_model.safetensors'
scores = {}
for suite, n, timing in [('General-5',5,0), ('Canary',50,0), ('OptBench-v4',60,25), ('OptBench-v5h',42,10)]:
    scores[suite] = dict(passed=n-1,total=n,cached=False,device='cuda',timing_iters_requested=timing)
    with (root / (suite + '.jsonl')).open('x') as f:
        for i in range(n):
            result = dict(task_id=str(i),passed=i>0)
            if timing:
                result['verification'] = dict(verdict='pass' if i else 'fail')
            print(json.dumps(result), file=f)
(root / 'eval.json').write_text(json.dumps(dict(family=family, scores=scores,
    adapter_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())))
''')
    return root


def test_fisher_is_mean_of_per_example_squared_weight_gradients():
    layer = torch.nn.Linear(3, 2, bias=False)
    model = torch.nn.Sequential(layer)
    xs = [torch.ones(1, 2, 3), torch.arange(6.).reshape(1, 2, 3)]
    expected = torch.stack([torch.autograd.grad(model(x).square().sum(), layer.weight)[0].square()
                            for x in xs]).mean(0)
    model.requires_grad_(False)
    fisher = run.projection_fisher(model, ['0'], xs, lambda x: model(x.requires_grad_()).square().sum())
    torch.testing.assert_close(fisher['0'], expected)
    assert not layer._forward_hooks


def test_calibration_freezes_active_champion_and_only_uses_replay(monkeypatch):
    import train_qlora

    tokenizer = object()
    model = Mock(active_adapters=['default'], device='cpu')
    model.eval.return_value = model
    model.get_model_status.return_value.enabled = True
    model.return_value.loss = torch.tensor(0.25)
    peft = Mock()
    peft.from_pretrained.return_value = model
    monkeypatch.setitem(sys.modules, 'peft', SimpleNamespace(PeftModel=peft))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda path: tokenizer)))
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda index: SimpleNamespace(total_memory=96 * 2**30))
    monkeypatch.setattr(recipe, 'load_for_inference', Mock(return_value='base'))
    monkeypatch.setattr(recipe, 'targets', lambda base, family: [TARGET])
    encode = Mock(return_value=[{'input_ids': [1, 2], 'labels': [-100, 2]}])
    monkeypatch.setattr(train_qlora, 'answer_only', encode)

    def probe(policy, names, examples, loss):
        assert policy is model and names == [KEY]
        assert loss(examples[0]) == 0.25
        assert model.call_args.kwargs['use_cache'] is False
        return {KEY: torch.ones(1)}

    monkeypatch.setattr(run, 'projection_fisher', probe)
    rows = [{'replay': True}, {'domain': 'rl'}]
    assert KEY in run.measure_fisher(FAMILY, 'pin', 'champ', rows, [TARGET])
    peft.from_pretrained.assert_called_once_with('base', 'champ')
    model.requires_grad_.assert_called_once_with(False)
    model.enable_input_require_grads.assert_called_once()
    encode.assert_called_once_with(rows[:1], tokenizer, 4096)
    model.active_adapters = []
    with pytest.raises(ValueError, match='inactive'):
        run.measure_fisher(FAMILY, 'pin', 'champ', rows, [TARGET])


def test_pair_flow_respects_both_scales_without_relaxing_specialist_guard():
    from calibflow_lora import calibflow_merge_lora, calibflow_pair

    a, b = torch.eye(2, 6), torch.eye(4, 2)
    with pytest.raises(ValueError, match='4–16'):
        calibflow_merge_lora([a, a], [b, b])
    left = (b, a, 0.5)
    right = (torch.roll(b, 2, 0), torch.roll(a, 2, 1), 1.5)
    ma, mb = calibflow_pair(left, right)
    ra, rb = calibflow_pair(right, left)
    torch.testing.assert_close(mb @ ma, rb @ ra)
    assert torch.isfinite(mb @ ma).all() and (mb @ ma)[2, 2] > (mb @ ma)[0, 0] > 0


def test_default_on_real_soups_matched_worker_and_gate(payload):
    assert run.main(['eval', FAMILY, '--champion-adapter', 'champ']) == 0
    out = payload / 'comparison'
    report = json.loads((out / 'eval.json').read_text())
    assert report['schema'] == 'five-domain-eval/1' and report['post_merge'] is True
    assert report['family'] == FAMILY and report['revision'] == 'pin'
    legs = report['legs']
    assert set(legs) == {'raw', 'champion', 'calibflow', 'catalyst', 'swudi', 'breadcrumbs_ties', 'ties'}
    assert len({leg['adapter_sha256'] for leg in legs.values()}) == len(legs)
    for name, leg in legs.items():
        assert leg['scores'] == legs['raw']['scores'] and len(leg['scores']) == 4
        if name != 'champion':
            assert not leg['gate']['eligible']  # a tie is not a win
        if name not in {'raw', 'champion'}:
            sd, cfg = soup.load_adapter_dir(out / name / 'run/adapter')
            assert soup.lora_parent_rank(sd) == cfg['r']
            assert cfg['base_model_name_or_path'] == BASE
    assert not (payload / 'eval.json').exists()  # never replace an archived receipt
    with pytest.raises(ValueError, match='new or empty'):
        run.main(['eval', FAMILY, '--champion-adapter', 'champ'])


@pytest.mark.parametrize('options', [[], ['--champion-adapter', 'champ', '--no-post-merge']])
def test_raw_only(payload, options):
    run.main(['eval', FAMILY, *options])
    report = json.loads((payload / 'comparison/eval.json').read_text())
    assert report['post_merge'] is False and list(report['legs']) == ['raw']


def test_train_plan_drives_existing_worker_eval(payload, monkeypatch, capsys):
    import train_qlora

    argv = ['train_qlora.py', '--model', FAMILY, '--five-domain', 'cloudrift-96gb',
            '--corpus', 'train.jsonl', '--out', 'run', '--dry-run', '--champion-adapter', 'champ']
    monkeypatch.setattr(sys, 'argv', argv)
    assert train_qlora.main() == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['post_merge'] is True and plan['champion_adapter'] == 'champ'
    receipt = payload / 'run/train_receipt.json'
    dump(receipt, {**json.loads(receipt.read_text()), **plan})
    with pytest.raises(SystemExit) as done:
        run.dispatch(['eval', FAMILY])
    assert done.value.code == 0
    legacy = json.loads((payload / 'eval.json').read_text())
    assert legacy['scores'] == legacy['legs']['raw']['scores'] and 'catalyst' in legacy['legs']
    monkeypatch.setattr(sys, 'argv', argv + ['--no-post-merge'])
    assert train_qlora.main() == 0
    assert not json.loads(capsys.readouterr().out.splitlines()[-1])['post_merge']


def test_worker_preserves_legacy_eval_without_champion(payload):
    assert run.dispatch(['eval', FAMILY]) is None
    assert not (payload / 'comparison').exists()


def test_explicit_enable_needs_champion(payload):
    with pytest.raises(SystemExit):
        run.main(['eval', FAMILY, '--post-merge'])


@pytest.mark.parametrize('change', [
    dict(use_dora=True), dict(base_model_name_or_path='wrong'), dict(r=42), dict(lora_alpha=0),
    dict(revision='other'), dict(bias='all'), dict(alora_invocation_tokens=[1]),
])
def test_bad_parent_refused(payload, change):
    cfg = Path('champ/adapter_config.json')
    dump(cfg, {**json.loads(cfg.read_text()), **change})
    with pytest.raises(ValueError):
        run.main(['eval', FAMILY, '--champion-adapter', 'champ'])
    assert not (payload / 'comparison/eval.json').exists()


@pytest.mark.parametrize('file,change', [
    ('manifest.json', dict(revision='stale')),
    ('run/train_receipt.json', dict(corpus_sha256='stale')),
    ('run/train_receipt.json', dict(steps_completed=209)),
    ('run/train_receipt.json', dict(targets=['wrong'])),
])
def test_stale_or_incomplete_training_refused(payload, file, change):
    path = payload / file
    dump(path, {**json.loads(path.read_text()), **change})
    with pytest.raises(ValueError):
        run.main(['eval', FAMILY, '--champion-adapter', 'champ'])
    assert not (payload / 'comparison/eval.json').exists()


@pytest.mark.parametrize('before,after', [
    ("verdict='pass'", "verdict='fail'"),
    ("task_id=str(i)", "task_id='duplicate'"),
    ("family=family", "family='wrong'"),
    ("adapter_sha256=hashlib.sha256(weights.read_bytes()).hexdigest()", "adapter_sha256='stale'"),
])
def test_invalid_worker_evidence_aborts_comparison(payload, before, after):
    worker = Path('worker.py')
    worker.write_text(worker.read_text().replace(before, after))
    with pytest.raises(ValueError):
        run.main(['eval', FAMILY])
    assert not (payload / 'comparison/eval.json').exists()


def test_strict_win_cannot_hide_a_regression_against_raw(payload, monkeypatch):
    original = run.worker_eval

    def score(family, adapter, leg):
        original(family, adapter, leg)
        suite = 'OptBench-v4' if leg.name == 'candidate' else 'Canary'
        if leg.name == 'champion':
            return
        rows = leg / f'{suite}.jsonl'
        lines = rows.read_text().splitlines()
        lines[0] = json.dumps(dict(task_id='0', passed=True, verification={'verdict': 'pass'}))
        rows.write_text('\n'.join(lines))
        path = leg / 'eval.json'
        receipt = json.loads(path.read_text())
        receipt['scores'][suite]['passed'] += 1
        dump(path, receipt)

    monkeypatch.setattr(run, 'worker_eval', score)
    paths = dict(raw=payload / 'run/adapter', champion=Path('champ'), candidate=Path('champ'))
    gate = run.evaluate(FAMILY, paths, payload)['candidate']['gate']
    assert gate['beats_primary'] and not gate['eligible']
    assert gate['regressions'][0]['metric'] == 'Canary'


@pytest.mark.parametrize('bad', ['cached=True', 'total=1', "device='cpu'", 'passed=0', 'timing_iters_requested=0'])
def test_worker_cannot_bypass_guards(payload, bad):
    worker = Path('worker.py')
    worker.write_text(worker.read_text() + f"\nscores['OptBench-v4'].update({bad})\n" +
                      "p=root/'eval.json'\np.write_text(json.dumps(dict(json.loads(p.read_text()), scores=scores)))\n")
    with pytest.raises(ValueError):
        run.main(['eval', FAMILY])
    assert not (payload / 'comparison/eval.json').exists()
