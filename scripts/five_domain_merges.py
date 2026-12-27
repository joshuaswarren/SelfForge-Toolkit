"""Two-parent five-domain candidates. Work one projection at a time, never a dense checkpoint."""

from contextlib import ExitStack

import torch

import adapter_soup_lab as soup
import catalyst_merge as catalyst
from calibflow_lora import _module_scale, calibflow_pair


def projection_fisher(model, names, examples, loss):
    """Empirical diagonal Fisher of the *effective* weight, even on a frozen NF4 base."""
    totals = {}

    def capture(name):
        def hook(module, inputs, output):
            x = inputs[0].detach().flatten(0, -2)

            def backward(dy):
                # Sum over tokens before squaring; each backward is one replay example.
                grad = dy.flatten(0, -2).float().T @ x.float()
                totals[name] = totals.get(name, 0) + grad.square().cpu()

            output.register_hook(backward)
        return hook

    if not examples:
        raise ValueError('Fisher requires retained replay examples')
    with ExitStack() as hooks:
        for name in names:
            hooks.callback(model.get_submodule(name).register_forward_hook(capture(name)).remove)
        for example in examples:
            value = loss(example)
            if not torch.isfinite(value):
                raise ValueError('non-finite replay loss')
            value.backward()
    return {name: totals[name] / len(examples) for name in names}


def load_parent(path, base, revision, targets):
    sd, cfg = soup.load_adapter_dir(path)
    soup.validate_plain_lora_config(cfg, source=str(path))
    if cfg.get('base_model_name_or_path') != base or cfg.get('revision') not in (None, revision):
        raise ValueError(f'{path}: wrong base or revision')
    rank = soup.lora_parent_rank(sd)
    if rank <= 0 or not {'r', 'lora_alpha', 'peft_type'} <= cfg.keys():
        raise ValueError(f'{path}: incomplete LoRA config or invalid rank')
    _module_scale(cfg, str(path), rank)
    expected = {f'base_model.model.{t}.lora_{side}.weight' for t in targets for side in 'AB'}
    if set(sd) != expected or any(not t.is_floating_point() or not torch.isfinite(t).all() for t in sd.values()):
        raise ValueError(f'{path}: invalid factors or target mismatch')
    return sd, cfg['lora_alpha']


def graft(name, champion, raw, alphas, fisher):
    # In effective-delta space, the shared pretrained base is zero. This is
    # Catalyst's pretrained-sim graft, NOT a simulated finetuning run.
    post, meta = soup.lora_to_effective_deltas(champion, lora_alpha=alphas[0])
    update, _ = soup.lora_to_effective_deltas(raw, lora_alpha=alphas[1])
    counts = {}
    variants = dict(catalyst.merge(post, {name: torch.zeros_like(post[name])}, update, fisher,
                                   rho=0.5, lambdas=[0.5], dtype=torch.float32, report=counts))
    catalyst.check_report(counts)
    return soup.effective_deltas_to_lora({name: variants[name][0.5]}, meta,
                                         target_rank=meta[name]['in_rank'], lora_alpha=alphas[0])


def build_candidates(out, parents, template, fisher):
    states, alphas = zip(*parents)
    names, factors, meta = soup._extract_lora_parents(states, alphas, active_count=2)
    methods = ('swudi', 'breadcrumbs_ties', 'ties')
    candidates = {method: {} for method in (*methods, 'calibflow', 'catalyst')}
    errors = {}
    for name in names:
        ka, kb = meta[name]['key_A'], meta[name]['key_B']
        pair = [{ka: sd[ka], kb: sd[kb]} for sd in states]
        a, b = calibflow_pair(*factors[name])
        candidates['calibflow'].update({ka: a.contiguous(), kb: b.contiguous()})
        grafted, error = graft(name, pair[0], pair[1], alphas, fisher)
        candidates['catalyst'].update(grafted)
        errors.update(error)
        for method in methods:
            merged, _ = soup.build_soup_candidate(soup.SoupSpec(method, method, {}), *pair,
                                                  lora_alpha=alphas[0], rl_lora_alpha=alphas[1])
            candidates[method].update(merged)
    paths = {}
    for method, sd in candidates.items():
        rank = soup.lora_parent_rank(sd)
        alpha = rank if method == 'calibflow' else alphas[0]
        if not all(torch.isfinite(t).all() for t in sd.values()):
            raise ValueError(f'non-finite {method} candidate')
        paths[method] = out / method / 'run/adapter'
        soup.save_adapter_dir(sd, paths[method], template_dir=template, cfg_override={'r': rank, 'lora_alpha': alpha})
    return paths, errors
