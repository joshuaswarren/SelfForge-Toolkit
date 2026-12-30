"""Matched comparison from a three-class payload root with the pinned #503 worker.

    python scripts/run_five_domain.py eval SelfForge-30B-Dense --champion-adapter gen7

For automatic dispatch, apply tools/five_domain_post_merge.patch to worker.py
after #503. Pass --champion-adapter to guarded.py at training or worker.py at
eval. The worker's normal `eval FAMILY` reads the plan from train_receipt.json.
Standalone eval writes comparison/ only, preserving archived raw receipts.
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

import adapter_soup_lab as soup
import five_domain_corpus as corpus
import five_domain_recipe as recipe
from five_domain_merges import build_candidates, load_parent, projection_fisher
from train_qlora import add_post_merge_options

SUITES = {'General-5': (5, 0), 'Canary': (50, 0), 'OptBench-v4': (60, 25), 'OptBench-v5h': (42, 10)}


def measure_fisher(family, revision, champion, rows, targets):
    from peft import PeftModel
    from transformers import AutoTokenizer
    from sft_overfit_guard import is_replay
    from train_qlora import answer_only

    recipe.check_device(torch.cuda.get_device_properties(0), 'cloudrift-96gb')
    base = recipe.load_for_inference(family, revision=revision)
    if set(recipe.targets(base, family)) != set(targets):
        raise ValueError('training receipt disagrees with pinned attention schedule')
    model = PeftModel.from_pretrained(base, str(champion)).eval()
    if model.get_model_status().enabled is not True or not model.active_adapters:
        raise ValueError('inactive champion')
    model.requires_grad_(False)
    model.enable_input_require_grads()
    tok = AutoTokenizer.from_pretrained(str(Path('out') / family / 'run/adapter'))
    examples = answer_only([row for row in rows if is_replay(row)][:8], tok, 4096)

    def loss(example):
        batch = {k: torch.tensor([v], device=model.device) for k, v in example.items()}
        return model(**batch, use_cache=False).loss

    return projection_fisher(model, [f'base_model.model.{t}' for t in targets], examples, loss)


def worker_eval(family, adapter, leg):
    # The production worker owns PEFT activation, decoding and isolated verification.
    # Give each invocation a fresh out/FAMILY without swapping the real run/adapter.
    with tempfile.TemporaryDirectory(dir=leg.parent) as tmp:
        cwd = Path(tmp)
        for name in ('scripts', 'eval_pkg', 'specs', 'verify.py', 'verify_v5h_subproc.py', 'revisions.json'):
            (cwd / name).symlink_to(Path(name).resolve())
        root = cwd / 'out' / family
        (root / 'run').mkdir(parents=True)
        (root / 'run/adapter').symlink_to(adapter.resolve())
        subprocess.run([sys.executable, str(Path('worker.py').resolve()), 'eval', family], cwd=cwd,
                       env={**os.environ, 'PYTHONPATH': 'scripts:eval_pkg'}, check=True)
        leg.mkdir(parents=True, exist_ok=True)
        for file in ['eval.json', *(f'{s}.jsonl' for s in SUITES)]:
            (root / file).replace(leg / file)


def verified_pass(row, timing):
    passed = row['passed']
    if type(passed) is not bool or (timing and passed != (row['verification']['verdict'] == 'pass')):
        raise ValueError(f"invalid verification for {row['task_id']}")
    return passed


def check_suite(path, score, suite):
    total, timing = SUITES[suite]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    ids = [row['task_id'] for row in rows]
    if len(ids) != total or len(set(ids)) != total:
        raise ValueError(f'{suite}: incomplete task records')
    if (score['cached'] is not False or score['device'] != 'cuda' or score['timing_iters_requested'] != timing
            or score['total'] != total or score['passed'] != sum(verified_pass(r, timing) for r in rows)):
        raise ValueError(f'{suite}: invalid worker score or verification settings')
    return ids


def evaluate(family, paths, out):
    legs, tasks, metrics = {}, {}, {}
    for name, adapter in paths.items():
        leg = out / name
        digest = hashlib.sha256((adapter / 'adapter_model.safetensors').read_bytes()).hexdigest()
        worker_eval(family, adapter, leg)
        receipt = json.loads((leg / 'eval.json').read_text())
        if receipt['family'] != family or receipt['adapter_sha256'] != digest or receipt['scores'].keys() != SUITES.keys():
            raise ValueError(f'{name}: wrong family, adapter or suites')
        for suite, score in receipt['scores'].items():
            ids = check_suite(leg / f'{suite}.jsonl', score, suite)
            if ids != tasks.setdefault(suite, ids):
                raise ValueError(f'{name}: unmatched {suite} tasks')
        legs[name] = receipt
        metrics[name] = {s: score['passed'] for s, score in receipt['scores'].items()}
    if 'champion' in legs:
        for name in legs.keys() - {'champion'}:
            legs[name]['gate'] = soup.evaluate_promotion_gate(
                metrics[name], metrics['champion'], sft_metrics=metrics['raw'],
                primary_metric=('OptBench-v4', 'higher'), guard_metrics=dict.fromkeys(SUITES, 'higher'))
    return legs


def prepare(family, root, train):
    base = recipe.MODELS[family]['model']
    revision = json.loads(Path('revisions.json').read_text())[base]
    manifest = json.loads((root / 'manifest.json').read_text())
    rows, report = corpus.preflight(root / 'train.jsonl')
    identity = dict(family=family, corpus_sha256=report['corpus_sha256'])
    expected = dict(identity, base=base, revision=revision)
    if not revision or manifest['logging_nan_inf_filter'] is not False or not expected.items() <= manifest.items():
        raise ValueError('replay manifest mismatch')
    if not dict(identity, model=base, steps_target=300).items() <= train.items():
        raise ValueError('training receipt mismatch')
    recipe.verify_progress(train['steps_completed'], train['steps_target'], train['loss'])
    return base, revision, rows


def dispatch(argv):
    """Intercept only configured comparisons; nested, isolated worker legs have no train receipt."""
    root = Path('out') / argv[1]
    receipt = root / 'run/train_receipt.json'
    if len(argv) == 2:
        if not receipt.exists():
            return
        train = json.loads(receipt.read_text())
        if not train.get('post_merge', bool(train.get('champion_adapter'))):
            return
    if (root / 'eval.json').exists():
        raise ValueError('existing eval.json: use standalone comparison for archived runs')
    main(argv)
    report = json.loads((root / 'comparison/eval.json').read_text())
    raw = report['legs']['raw']
    # Keep the controller's original raw SHA and four-score contract.
    with (root / 'eval.json').open('x') as file:
        json.dump({**report, 'scores': raw['scores'], 'adapter_sha256': raw['adapter_sha256']}, file, allow_nan=False)
    raise SystemExit(0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['eval'])
    parser.add_argument('family', choices=recipe.MODELS)
    add_post_merge_options(parser)
    args = parser.parse_args(argv)
    if not __debug__ or os.getenv('PYTHONOPTIMIZE'):
        parser.error('worker assertions must be enabled')
    root = Path('out') / args.family
    train = json.loads((root / 'run/train_receipt.json').read_text())
    try:
        plan = recipe.evaluation_plan(args, train)
    except ValueError as error:
        parser.error(str(error))
    enabled = plan['post_merge']
    with soup.staged_grid(root / 'comparison') as out:
        base, revision, rows = prepare(args.family, root, train)
        raw = root / 'run/adapter'
        paths = {'raw': raw}
        raw_parent = load_parent(raw, base, revision, train['targets'])
        report: dict[str, object] = dict(schema='five-domain-eval/1', family=args.family, revision=revision,
                      corpus_sha256=train['corpus_sha256'], post_merge=enabled)
        if enabled:
            champion = paths['champion'] = Path(plan['champion_adapter'])
            prior = load_parent(champion, base, revision, train['targets'])
            fisher = measure_fisher(args.family, revision, champion, rows, train['targets'])
            gc.collect()
            torch.cuda.empty_cache()
            candidates, errors = build_candidates(out, [prior, raw_parent], raw, fisher)
            paths.update(candidates)
            report['catalyst'] = dict(mode='pretrained-sim-graft', fisher_on='retained', rho=0.5,
                                      scale=0.5, refactor_error_pct=errors)
        report['legs'] = evaluate(args.family, paths, out)
        (out / 'eval.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(root / 'comparison/eval.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
