#!/usr/bin/env python3
"""Two-pass CalibFlow for local 2-D weights ([out_features, in_features]).

Method: https://arxiv.org/abs/2612.38977. Save frozen-base layer inputs under
matching tensor names; no model loading or activation collection is performed.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _activation_factor(rows: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Return a factor X for the unit-trace activation Gram X.T @ X."""
    if rows.ndim not in (2, 3) or rows.shape[-1] != weight.shape[1]:
        raise ValueError("activations must be [rows, in_features] or [prompts, tokens, in_features]")
    if rows.ndim == 2:
        rows = rows.unsqueeze(0)
    elif rows.shape[1] > 32:
        positions = torch.arange(32, device=rows.device) * rows.shape[1] // 32
        rows = rows.index_select(1, positions)
    blocks = rows.to(weight)
    norms = torch.linalg.vector_norm(blocks, dim=(-2, -1))
    nonempty = norms > 0
    blocks = blocks[nonempty] / norms[nonempty, None, None]
    return blocks.reshape(-1, weight.shape[1]) / math.sqrt(max(1, blocks.shape[0]))


@lru_cache(maxsize=4)
def _cheb_phi1_coeffs(gamma: float, degree: int) -> tuple[float, ...]:
    """Chebyshev coefficients of phi_1(-x) = (1 - exp(-x)) / x on [0, inf)
    under the Möbius map u = 1 / (1 + gamma * x) in (0, 1], s = 2 * u - 1.
    """
    n_nodes = max(degree + 1, 256)
    k = np.arange(n_nodes, dtype=np.float64)
    theta = math.pi * (k + 0.5) / n_nodes
    u = 0.5 * (np.cos(theta) + 1.0)
    x = (1.0 - u) / (gamma * u)
    f = np.where(x > 0.0, -np.expm1(-x) / x, 1.0)
    j = np.arange(degree + 1, dtype=np.float64)[:, None]
    coeffs = (2.0 / n_nodes) * (np.cos(j * theta[None, :]) @ f)
    coeffs[0] *= 0.5
    return tuple(float(v) for v in coeffs)


def _eigh_spectral_step(hessian: torch.Tensor, gradient: torch.Tensor, time: float) -> torch.Tensor:
    """Apply the finite-time response via symmetric eigendecomposition."""
    eigenvalues, modes = torch.linalg.eigh(hessian)
    z = time * eigenvalues.clamp_min_(0)
    phi = torch.where(z > 0, -torch.expm1(-z) / z, 1.0)
    return ((gradient @ modes) * (time * phi)) @ modes.mT


def _spectral_step(hessian: torch.Tensor, gradient: torch.Tensor, time: float) -> torch.Tensor:
    """Apply the finite-time response for PSD ``hessian``, including the zero-time limit.

    When ``gradient`` has far fewer rows than ``hessian`` is wide, evaluate
    ``G @ (time * phi_1(-time * H))`` via a single real Cholesky inverse of
    ``I + gamma * time * H`` and a Clenshaw Chebyshev recurrence in
    ``S = 2 * (I + gamma * time * H)^(-1) - I``. This achieves uniform error
    ``2.7e-8`` (FP32, deg 14) / ``2.1e-15`` (FP64, deg 32) on ``[0, inf)``
    with automatic fallback to ``eigh`` for wide gradients, extreme trace
    conditioning, or non-SPD inputs.
    """
    if time == 0.0 or hessian.shape[0] == 0 or gradient.shape[0] == 0:
        return torch.zeros_like(gradient)

    n = hessian.shape[0]
    q = gradient.shape[0]
    is_f64 = hessian.dtype == torch.float64
    if is_f64:
        use_cholesky = n >= 128 and q * 20 <= n * 3
    else:
        use_cholesky = n >= 64 and (q * 2 <= n if n <= 256 else q * 5 <= n * 2)
    if use_cholesky:
        gamma, degree, cond_cap = (0.05, 32, 1e8) if is_f64 else (0.10, 14, 1e4)
        trace_bound = float(hessian.diagonal().sum().item())
        if math.isfinite(trace_bound) and 0.0 <= gamma * time * trace_bound <= cond_cap:
            # Cholesky reads one triangle only: symmetrise so FP32 Gram skew
            # cannot silently select a side before the factorisation.
            sym = hessian.add(hessian.mT).mul_(0.5)
            # PSD certificate: the shifted factorisation below only proves
            # I + gamma*t*H is definite (lambda_min > -1/(gamma*t)); the
            # polynomial is fitted on x >= 0 and the Clenshaw series diverges
            # off-interval, so a slightly indefinite H must fall back to eigh.
            # A trace-scaled jitter admits exact-zero eigenvalues of singular
            # Grams while bounding the residual S overshoot below ~1.02.
            eps = (1e-12 if is_f64 else 1e-6) * max(trace_bound, 1.0)
            cert = sym.clone()
            cert.diagonal().add_(eps)
            _, cert_info = torch.linalg.cholesky_ex(cert)
            del cert
            if int(cert_info.item()) == 0:
                shifted = sym * (gamma * time)
                shifted.diagonal().add_(1.0)
                factor, info = torch.linalg.cholesky_ex(shifted)
                if int(info.item()) == 0:
                    coeffs = _cheb_phi1_coeffs(gamma, degree)
                    s_mat = torch.cholesky_inverse(factor)
                    s_mat.mul_(2.0).diagonal().sub_(1.0)
                    b1 = gradient * coeffs[-1]
                    b2 = gradient.new_zeros(gradient.shape)
                    for ck in coeffs[-2:0:-1]:
                        b2.addmm_(b1, s_mat, beta=-1.0, alpha=2.0).add_(gradient, alpha=ck)
                        b1, b2 = b2, b1
                    return b2.addmm_(b1, s_mat, beta=-1.0, alpha=1.0).add_(gradient, alpha=coeffs[0]).mul_(time)

    return _eigh_spectral_step(hessian, gradient, time)


def _dual_step(factors: list[torch.Tensor], residuals: list[torch.Tensor], time: float) -> torch.Tensor:
    """For H = F.T @ F and gradient = P @ F, use F f(H) = f(F @ F.T) F."""
    joined = torch.cat(factors)
    projected = torch.cat([r @ f.mT for r, f in zip(residuals, factors)], dim=1)
    return _spectral_step(joined @ joined.mT, projected, time) @ joined


# Dispatch gate for the cached-Gram dense path. The count covers the resident
# Gram stack (contributing * width^2); true peak also holds p_stack, g_stack,
# m_stack and the delta stack, roughly 2-3x this figure before temporaries.
_DENSE_GRAM_MAX_ELEMENTS = 16_000_000


def _calibrate_weights(log_residuals: torch.Tensor | Sequence[torch.Tensor]) -> torch.Tensor:
    log_r = log_residuals if isinstance(log_residuals, torch.Tensor) else torch.stack(list(log_residuals))
    centered = log_r - torch.quantile(log_r, 0.5)
    spread = (1.4826 * torch.quantile(centered.abs(), 0.5)).clamp_min(0.25)
    return (math.log(1.26) * (centered / (2.0 * spread)).tanh()).softmax(0) * log_r.numel()


def _compute_alphas(alignments: Sequence[float], contributing: Sequence[int]) -> list[float]:
    mean_alignment = sum(alignments[i] for i in contributing) / len(contributing)
    return [
        min(0.62, max(0.24, 0.42 + 0.75 * (mean_alignment - a) / mean_alignment))
        if mean_alignment > 1e-8
        else 0.42
        for a in alignments
    ]


def _dual_flow(
    base_work: torch.Tensor,
    deltas_stack: torch.Tensor,
    norms: Sequence[float],
    rows: Sequence[torch.Tensor],
    anchor: torch.Tensor,
    lam: float,
    initial: torch.Tensor,
    contributing: Sequence[int],
    active: Sequence[int],
    time: float,
) -> torch.Tensor:
    """Single-Gram zero-materialization dual path when factor_count < width."""
    count = deltas_stack.shape[0]
    out_dim = base_work.shape[0]
    raw_parts: list[torch.Tensor] = []
    x_spans: dict[int, tuple[int, int]] = {}
    d_spans: dict[int, tuple[int, int]] = {}
    f_spans: dict[int, tuple[int, int]] = {}
    off = 0
    for i in contributing:
        f_start = off
        if rows[i].numel():
            raw_parts.append(rows[i])
            x_spans[i] = (off, off + rows[i].shape[0])
            off += rows[i].shape[0]
        if norms[i]:
            raw_parts.append(deltas_stack[i])
            d_spans[i] = (off, off + out_dim)
            off += out_dim
        f_spans[i] = (f_start, off)
    anchor_span: tuple[int, int] | None = None
    if lam:
        raw_parts.append(anchor)
        anchor_span = (off, off + anchor.shape[0])
        off += anchor.shape[0]

    raw_f = torch.cat(raw_parts, dim=0)
    g_raw = raw_f @ raw_f.mT

    alignments = [0.0] * count
    for i in contributing:
        if i in d_spans and i in x_spans:
            ds, de = d_spans[i]
            xs, xe = x_spans[i]
            dx_sq = g_raw[ds:de, xs:xe].square().sum()
            dd_norm = g_raw[ds:de, ds:de].norm()
            xx_norm = g_raw[xs:xe, xs:xe].norm()
            alignments[i] = (dx_sq / (dd_norm * xx_norm)).item()
    alphas = _compute_alphas(alignments, contributing)

    row_scale = base_work.new_ones((off,))
    for i in contributing:
        has_x = i in x_spans
        has_d = i in d_spans
        if has_x and has_d:
            a = alphas[i]
            xs, xe = x_spans[i]
            ds, de = d_spans[i]
            row_scale[xs:xe] = math.sqrt(a)
            row_scale[ds:de] = math.sqrt((1.0 - a) / norms[i])
        elif has_d:
            ds, de = d_spans[i]
            row_scale[ds:de] = 1.0 / math.sqrt(norms[i])
    g_base = g_raw * (row_scale[:, None] * row_scale[None, :])

    # Every active D_i sits in raw_f[ds:de], so D_i @ F_base.mT is a scaled slice of g_raw.
    initial_raw_f = base_work.new_zeros((out_dim, off))
    for i in active:
        ds, de = d_spans[i]
        initial_raw_f.add_(g_raw[ds:de, :])
    c0_f = initial_raw_f * row_scale[None, :]

    projected_base = -c0_f.clone()
    cf_by_idx: dict[int, torch.Tensor] = {}
    for i in active:
        ds, de = d_spans[i]
        fs, fe = f_spans[i]
        cf_i = g_raw[ds:de, fs:fe] * row_scale[None, fs:fe]
        cf_by_idx[i] = cf_i
        projected_base[:, fs:fe].add_(cf_i)

    def _dual_weights_vec(w_vec: Sequence[float]) -> torch.Tensor:
        s = base_work.new_empty((off,))
        for i in contributing:
            fs, fe = f_spans[i]
            s[fs:fe] = math.sqrt(w_vec[i])
        if anchor_span is not None:
            s[anchor_span[0]:anchor_span[1]] = math.sqrt(lam)
        return s

    weights = [1.0] * count
    if lam in (0.0, 1.0):
        step1 = _spectral_step(g_base, projected_base, time)
        pilot_f = c0_f + step1 @ g_base
    else:
        s1 = _dual_weights_vec(weights)
        g1 = g_base * (s1[:, None] * s1[None, :])
        step1 = _spectral_step(g1, projected_base * s1[None, :], time)
        pilot_f = c0_f + (step1 * s1[None, :]) @ g_base

    log_residuals = []
    for i in active:
        fs, fe = f_spans[i]
        cf_i = cf_by_idx[i]
        error_energy = (pilot_f[:, fs:fe] - cf_i).square().sum()
        delta_energy = cf_i.square().sum()
        log_residuals.append((error_energy / delta_energy.clamp_min(1e-12)).clamp_min(1e-12).log())
    for i, weight in zip(active, _calibrate_weights(log_residuals).tolist()):
        weights[i] = weight

    s2 = _dual_weights_vec(weights)
    g_base.mul_(s2[:, None] * s2[None, :])
    step2 = _spectral_step(g_base, projected_base * s2[None, :], time)
    return initial + (step2 * (s2 * row_scale)[None, :]) @ raw_f


def _dense_cached_gram_flow(
    base_work: torch.Tensor,
    deltas_stack: torch.Tensor,
    norms: Sequence[float],
    rows: Sequence[torch.Tensor],
    anchor: torch.Tensor,
    lam: float,
    initial: torch.Tensor,
    contributing: Sequence[int],
    active: Sequence[int],
    time: float,
) -> torch.Tensor:
    """Batched cached-Gram dense path when K * width^2 fits the cache budget."""
    count = deltas_stack.shape[0]
    out_dim, width = base_work.shape
    d_active = deltas_stack if len(active) == count else deltas_stack[list(active)]
    p_stack = torch.bmm(d_active.mT, d_active)
    active_pos = {i: idx for idx, i in enumerate(active)}

    a_grams: dict[int, torch.Tensor] = {}
    dx_cache: dict[int, torch.Tensor] = {}
    alignments = [0.0] * count

    wide_act_idx = [
        i for i in contributing
        if rows[i].numel() and not (norms[i] and rows[i].shape[0] * 2 < width)
    ]
    if len(wide_act_idx) > 1 and len({rows[i].shape[0] for i in wide_act_idx}) == 1:
        x_batch = torch.stack([rows[i] for i in wide_act_idx])
        a_batch = torch.bmm(x_batch.mT, x_batch)
        for pos, i in enumerate(wide_act_idx):
            a_grams[i] = a_batch[pos]
    else:
        for i in wide_act_idx:
            a_grams[i] = rows[i].mT @ rows[i]

    for i in contributing:
        x, norm = rows[i], norms[i]
        if not (norm and x.numel()):
            continue
        p_i = p_stack[active_pos[i]]
        if i in a_grams:
            a_i = a_grams[i]
            alignments[i] = ((p_i * a_i).sum() / (p_i.norm() * a_i.norm())).item()
        else:
            dx_i = deltas_stack[i] @ x.mT
            dx_cache[i] = dx_i
            xx_norm = (x @ x.mT).norm()
            alignments[i] = (dx_i.square().sum() / (p_i.norm() * xx_norm)).item()

    alphas = _compute_alphas(alignments, contributing)

    if len(contributing) == len(active):
        for idx, i in enumerate(active):
            x, norm = rows[i], norms[i]
            if not x.numel():
                p_stack[idx].div_(norm)
            elif i in a_grams:
                a = alphas[i]
                p_stack[idx].mul_((1.0 - a) / norm).add_(a_grams.pop(i), alpha=a)
            else:
                a = alphas[i]
                p_stack[idx].mul_((1.0 - a) / norm).addmm_(x.mT, x, alpha=a)
        g_stack = p_stack
        g_active = g_stack
        contrib_pos = active_pos
    else:
        g_list = []
        for i in contributing:
            x, norm = rows[i], norms[i]
            if not x.numel():
                g_i = p_stack[active_pos[i]] / norm
            elif not norm:
                g_i = a_grams.pop(i)
            elif i in a_grams:
                a = alphas[i]
                g_i = a_grams.pop(i) * a + p_stack[active_pos[i]] * ((1.0 - a) / norm)
            else:
                a = alphas[i]
                g_i = torch.addmm(p_stack[active_pos[i]] * ((1.0 - a) / norm), x.mT, x, alpha=a)
            g_list.append(g_i)
        g_stack = torch.stack(g_list)
        contrib_pos = {i: idx for idx, i in enumerate(contributing)}
        g_active = g_stack[[contrib_pos[i] for i in active]]

    anchor_gram = (anchor.mT @ anchor).mul_(lam) if lam else None

    if all(out_dim + rows[i].shape[0] < width // 2 for i in active):
        m_parts = []
        for i in active:
            d, x, norm = deltas_stack[i], rows[i], norms[i]
            proxy_term = (d @ d.mT) @ d
            if not x.numel():
                m_i = proxy_term.div_(norm)
            else:
                a = alphas[i]
                dx_i = dx_cache.pop(i) if i in dx_cache else (d @ x.mT)
                m_i = proxy_term.mul_((1.0 - a) / norm).addmm_(dx_i, x, alpha=a)
            m_parts.append(m_i)
        m_stack = torch.stack(m_parts)
    else:
        m_stack = torch.bmm(d_active, g_active)
    delta_energies = (m_stack * d_active).sum(dim=(-2, -1))

    h1 = g_stack.sum(dim=0)
    if anchor_gram is not None:
        h1.add_(anchor_gram)
    grad1 = m_stack.sum(dim=0)
    grad1.addmm_(initial, h1, alpha=-1.0)
    pilot = initial + _spectral_step(h1, grad1, time)

    errs = pilot.unsqueeze(0) - d_active
    if all(out_dim + rows[i].shape[0] < width for i in active):
        e_list = []
        for idx, i in enumerate(active):
            err = errs[idx]
            d, x, norm = deltas_stack[i], rows[i], norms[i]
            has_x = bool(x.numel())
            c_p = (1.0 - alphas[i]) / norm if has_x else 1.0 / norm
            ee = (err @ d.mT).square().sum() * c_p
            if has_x:
                ee = ee + (err @ x.mT).square().sum() * alphas[i]
            e_list.append(ee)
        err_energies = torch.stack(e_list)
    elif out_dim > width:
        err_energies = (torch.bmm(errs.mT, errs) * g_active).sum(dim=(-2, -1))
    else:
        err_energies = (torch.bmm(errs, g_active) * errs).sum(dim=(-2, -1))

    cal = _calibrate_weights((err_energies / delta_energies.clamp_min(1e-12)).clamp_min(1e-12).log())
    if len(contributing) == len(active):
        w_contrib = cal
    else:
        w_contrib = base_work.new_ones((len(contributing),))
        for pos_a, i in enumerate(active):
            w_contrib[contrib_pos[i]] = cal[pos_a]

    h2 = (w_contrib @ g_stack.reshape(len(contributing), -1)).reshape(width, width)
    if anchor_gram is not None:
        h2.add_(anchor_gram)
    grad2 = (cal @ m_stack.reshape(len(active), -1)).reshape(out_dim, width)
    grad2.addmm_(initial, h2, alpha=-1.0)
    return initial + _spectral_step(h2, grad2, time)


def _dense_streaming_flow(
    base_work: torch.Tensor,
    deltas_stack: torch.Tensor,
    norms: Sequence[float],
    rows: Sequence[torch.Tensor],
    anchor: torch.Tensor,
    lam: float,
    initial: torch.Tensor,
    contributing: Sequence[int],
    active: Sequence[int],
    time: float,
) -> torch.Tensor:
    """Low-memory streaming dense path when K * width^2 exceeds the cache budget."""
    count = deltas_stack.shape[0]
    out_dim, width = base_work.shape
    dd_small: dict[int, torch.Tensor] = {}
    p_gram: dict[int, torch.Tensor] = {}
    a_gram: dict[int, torch.Tensor] = {}
    dx_small: dict[int, torch.Tensor] = {}
    da_large: dict[int, torch.Tensor] = {}
    alignments = [0.0] * count

    for i in contributing:
        d, x, norm = deltas_stack[i], rows[i], norms[i]
        d_norm: torch.Tensor | None = None
        if norm:
            if out_dim < width:
                dd_i = d @ d.mT
                dd_small[i] = dd_i
                d_norm = dd_i.norm()
            else:
                p_i = d.mT @ d
                p_gram[i] = p_i
                d_norm = p_i.norm()
        x_norm: torch.Tensor | None = None
        if x.numel():
            if x.shape[0] < width:
                x_norm = (x @ x.mT).norm()
            else:
                a_i = x.mT @ x
                a_gram[i] = a_i
                x_norm = a_i.norm()
        if d_norm is not None and x_norm is not None:
            if x.shape[0] < width:
                dx_i = d @ x.mT
                dx_small[i] = dx_i
                alignments[i] = (dx_i.square().sum() / (d_norm * x_norm)).item()
            elif i in p_gram:
                alignments[i] = ((p_gram[i] * a_gram[i]).sum() / (d_norm * x_norm)).item()
            else:
                da_i = d @ a_gram[i]
                da_large[i] = da_i
                alignments[i] = ((da_i * d).sum() / (d_norm * x_norm)).item()

    alphas = _compute_alphas(alignments, contributing)

    m_forcing: dict[int, torch.Tensor] = {}
    delta_energies_map: dict[int, torch.Tensor] = {}
    for i in active:
        d, x, norm = deltas_stack[i], rows[i], norms[i]
        proxy_term = dd_small.pop(i) @ d if i in dd_small else d @ p_gram[i]
        if not x.numel():
            m_i = proxy_term.div_(norm)
        else:
            a = alphas[i]
            if i in dx_small:
                act_term = dx_small.pop(i) @ x
            elif i in da_large:
                act_term = da_large.pop(i)
            else:
                act_term = d @ a_gram[i]
            m_i = proxy_term.mul_((1.0 - a) / norm).add_(act_term, alpha=a)
        m_forcing[i] = m_i
        delta_energies_map[i] = (m_i * d).sum()

    small_parts: list[torch.Tensor] = []
    small_spans: list[tuple[int, int, int]] = []
    small_off = 0
    for i in contributing:
        x, d, norm = rows[i], deltas_stack[i], norms[i]
        if x.numel() and i not in a_gram:
            scale_x = math.sqrt(alphas[i]) if norm else 1.0
            part = x * scale_x if scale_x != 1.0 else x
            small_parts.append(part)
            small_spans.append((i, small_off, small_off + x.shape[0]))
            small_off += x.shape[0]
        if norm and i not in p_gram:
            scale_d = math.sqrt((1.0 - alphas[i]) / norm) if x.numel() else 1.0 / math.sqrt(norm)
            small_parts.append(d * scale_d)
            small_spans.append((i, small_off, small_off + out_dim))
            small_off += out_dim
    anchor_gram_stream: torch.Tensor | None = None
    if lam:
        if anchor.shape[0] < width:
            small_parts.append(anchor * math.sqrt(lam))
            small_off += anchor.shape[0]
        else:
            anchor_gram_stream = (anchor.mT @ anchor).mul_(lam)

    f_small: torch.Tensor | None = None
    if small_parts:
        f_small = torch.cat(small_parts, dim=0) if len(small_parts) > 1 else small_parts[0].clone()

    def _flow_pass(w_vec: Sequence[float], *, pass2: bool) -> torch.Tensor:
        if f_small is not None:
            if pass2:
                w_row = base_work.new_ones((small_off,))
                for idx, rs, re in small_spans:
                    w_row[rs:re] = math.sqrt(w_vec[idx])
                f_small.mul_(w_row[:, None])
            hessian = f_small.mT @ f_small
        else:
            hessian = base_work.new_zeros((width, width))
        if anchor_gram_stream is not None:
            hessian.add_(anchor_gram_stream)
        for i, p_i in p_gram.items():
            c_p = (1.0 - alphas[i]) / norms[i] if rows[i].numel() else 1.0 / norms[i]
            hessian.add_(p_i, alpha=w_vec[i] * c_p)
        for i, a_i in a_gram.items():
            c_a = alphas[i] if norms[i] else 1.0
            hessian.add_(a_i, alpha=w_vec[i] * c_a)

        gradient = base_work.new_zeros(initial.shape)
        for i in active:
            gradient.add_(m_forcing[i], alpha=w_vec[i])
        gradient.addmm_(initial, hessian, alpha=-1.0)
        return initial + _spectral_step(hessian, gradient, time)

    weights = [1.0] * count
    pilot = _flow_pass(weights, pass2=False)

    log_residuals = []
    for i in active:
        d, x, norm = deltas_stack[i], rows[i], norms[i]
        err = pilot - d
        has_x = bool(x.numel())
        c_p = (1.0 - alphas[i]) / norm if has_x else 1.0 / norm
        if i in p_gram:
            if out_dim > width:
                err_p = ((err.mT @ err) * p_gram[i]).sum()
            else:
                err_p = ((err @ p_gram[i]) * err).sum()
        else:
            err_p = (err @ d.mT).square().sum()
        error_energy = err_p * c_p
        if has_x:
            if i in a_gram:
                err_x = ((err @ a_gram[i]) * err).sum()
            else:
                err_x = (err @ x.mT).square().sum()
            error_energy = error_energy + err_x * alphas[i]
        log_residuals.append((error_energy / delta_energies_map[i].clamp_min(1e-12)).clamp_min(1e-12).log())

    for i, weight in zip(active, _calibrate_weights(log_residuals).tolist()):
        weights[i] = weight
    return _flow_pass(weights, pass2=True)


@torch.no_grad()
def calibflow_merge(
    base: torch.Tensor,
    specialists: Sequence[torch.Tensor],
    activations: Sequence[torch.Tensor] | None = None,
    *,
    general: torch.Tensor | None = None,
    lambda_gen: float | None = None,
    time_horizon: float = 2.5,
) -> torch.Tensor:
    """Merge 4–16 direct descendants of a common base, returning the base dtype.

    Activations are frozen-base inputs in specialist order. If a metric is
    missing or zero, use the other metric alone. With neither, that specialist
    has no curvature. A zero delta with observed inputs still targets the base.
    An observed general domain targets the base with strength 1 by default.
    """
    count = len(specialists)
    if not 4 <= count <= 16 or (activations is not None and len(activations) != count):
        raise ValueError("expected 4–16 specialists and, if provided, one activation tensor per specialist")
    if base.ndim != 2 or not all(base.shape) or not base.is_floating_point() or any(
        x.shape != base.shape or not x.is_floating_point() for x in specialists
    ):
        raise ValueError("base and specialists must be nonempty floating-point matrices of the same shape")
    lam = float(general is not None) if lambda_gen is None else lambda_gen
    if not (math.isfinite(lam) and lam >= 0 and math.isfinite(time_horizon) and time_horizon >= 0):
        raise ValueError("lambda_gen and time_horizon must be finite and nonnegative")
    if lam and general is None:
        raise ValueError("positive lambda_gen requires general activations")

    base_work = base.to(torch.float64 if base.dtype == torch.float64 else torch.float32)
    deltas_stack = torch.stack([expert.to(base_work) for expert in specialists]).sub_(base_work)
    norms = deltas_stack.square().sum(dim=(-2, -1)).tolist()
    if not any(norms):
        return base.clone()

    out_dim, width = base.shape
    rows = ([_activation_factor(x, base_work) for x in activations] if activations is not None
            else [base_work.new_empty((0, width))] * count)
    anchor = _activation_factor(general, base_work) if lam and general is not None else rows[0][:0]
    if not anchor.numel():
        lam = 0.0

    initial = deltas_stack.sum(dim=0)
    if time_horizon == 0.0:
        return (base_work + initial).to(base.dtype)

    contributing = [i for i, (n, x) in enumerate(zip(norms, rows)) if n or x.numel()]
    active = [i for i in contributing if norms[i]]
    time = time_horizon * width / (len(contributing) + lam)

    factor_count = anchor.shape[0] + sum(
        (out_dim if n else 0) + x.shape[0] for x, n in zip(rows, norms)
    )
    if factor_count < width:
        merged_delta = _dual_flow(
            base_work, deltas_stack, norms, rows, anchor, lam, initial, contributing, active, time
        )
    elif len(contributing) * width * width <= _DENSE_GRAM_MAX_ELEMENTS:
        merged_delta = _dense_cached_gram_flow(
            base_work, deltas_stack, norms, rows, anchor, lam, initial, contributing, active, time
        )
    else:
        merged_delta = _dense_streaming_flow(
            base_work, deltas_stack, norms, rows, anchor, lam, initial, contributing, active, time
        )
    return (base_work + merged_delta).to(base.dtype)


@contextmanager
def open_tensor_bundle(path: Path):
    """Yield (keys, tensor reader) for local .safetensors, .npz or .npy files."""
    if path.suffix == ".safetensors":
        with safe_open(path, framework="pt", device="cpu") as bundle:
            yield bundle.keys(), bundle.get_tensor
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as bundle:
            yield bundle.files, lambda key: torch.from_numpy(bundle[key])
    elif path.suffix == ".npy":
        bundle = {"weight": torch.from_numpy(np.load(path, allow_pickle=False))}
        yield bundle.keys(), bundle.__getitem__
    else:
        raise ValueError(f"unsupported tensor bundle: {path}")


def _save_bundle(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    if path.suffix == ".safetensors":
        save_file({key: value.contiguous() for key, value in tensors.items()}, path)
    elif path.suffix in (".npz", ".npy"):
        arrays = {key: (value.float() if value.dtype == torch.bfloat16 else value).numpy()
                  for key, value in tensors.items()}
        if path.suffix == ".npz":
            np.savez(path, **arrays)
        elif len(arrays) == 1:
            np.save(path, next(iter(arrays.values())), allow_pickle=False)
        else:
            raise ValueError(".npy output requires exactly one tensor")
    else:
        raise ValueError(f"unsupported output bundle: {path}")


def add_calibflow_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base", type=Path, required=True, help="local base tensor bundle")
    parser.add_argument("--specialists", type=Path, nargs="+", required=True, help="4–16 local tensor bundles")
    parser.add_argument("--activations", type=Path, nargs="+", help="frozen-base inputs in specialist order")
    parser.add_argument("--general-activations", type=Path, help="frozen-base inputs for the general anchor")
    parser.add_argument("--lambda-gen", type=float, help="anchor strength (1 with general inputs, otherwise 0)")
    parser.add_argument("--time-horizon", type=float, default=2.5, help="width-normalized flow horizon")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_calibflow_options(parser)
    parser.add_argument("--tensor", action="append", help="merge only this tensor (repeatable); copy other keys")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    paths = [args.base, *args.specialists, *(args.activations or [])]
    if args.general_activations is not None:
        paths.append(args.general_activations)
    if not 4 <= len(args.specialists) <= 16 or (args.activations and len(args.activations) != len(args.specialists)):
        parser.error("pass 4–16 specialists and, optionally, the same number of activation bundles")
    if args.out.resolve() in {path.resolve() for path in paths}:
        parser.error("--out must be separate from the input bundles")
    with ExitStack() as stack:
        keys, base = stack.enter_context(open_tensor_bundle(args.base))
        specialists = [stack.enter_context(open_tensor_bundle(p))[1] for p in args.specialists]
        activations = [stack.enter_context(open_tensor_bundle(p))[1] for p in args.activations or []]
        general = (stack.enter_context(open_tensor_bundle(args.general_activations))[1]
                   if args.general_activations is not None else None)
        if args.tensor and (missing := set(args.tensor).difference(keys)):
            parser.error(f"unknown base tensors: {', '.join(sorted(missing))}")
        merged = {}
        for key in keys:
            value = base(key)
            if (args.tensor is None and value.ndim == 2 and value.is_floating_point()) or (
                args.tensor is not None and key in args.tensor
            ):
                value = calibflow_merge(
                    value, [read(key) for read in specialists], [read(key) for read in activations] or None,
                    general=general(key) if general is not None else None,
                    lambda_gen=args.lambda_gen, time_horizon=args.time_horizon,
                )
            merged[key] = value
        _save_bundle(args.out, merged)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
