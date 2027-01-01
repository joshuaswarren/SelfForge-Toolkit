from __future__ import annotations

import numpy as np
import pytest

from selfforge.science import reverse_query as rq


def test_word_count_and_fit_lognormal():
    assert rq.word_count("fix the  conv2d kernel\non arm64") == 6
    rng = np.random.default_rng(0)
    model = rq.LogNormalLength(26, 0.6)
    fit = rq.fit_lognormal(model.sample(20_000, rng))
    assert fit.median == pytest.approx(26, rel=0.03) and fit.sigma_log == pytest.approx(0.6, rel=0.05)


def test_length_matching_moves_median_to_target_and_yield_formula_holds():
    rng = np.random.default_rng(1)
    source, target = rq.LogNormalLength(36, 0.6), rq.LogNormalLength(26, 0.45)
    z = rng.normal(source.mu, source.sigma_log, 200_000)           # continuous lengths
    accept = rq.length_acceptance(np.exp(z), source, target, cap_quantile=1.0)
    kept = np.exp(z)[rng.random(z.size) < accept]
    assert np.median(kept) == pytest.approx(26, rel=0.02)
    assert np.std(np.log(kept)) == pytest.approx(0.45, rel=0.03)
    assert kept.size / z.size == pytest.approx(rq.lognormal_matching_yield(source, target), rel=0.05)
    assert rq.lognormal_matching_yield(target, source) == 0.0      # wider target: ratio unbounded


def test_length_report_flags_mismatch():
    rng = np.random.default_rng(2)
    ref = rq.LogNormalLength(26, 0.6).sample(2000, rng)
    same = rq.length_report(rq.LogNormalLength(26, 0.6).sample(2000, rng), ref)
    long = rq.length_report(rq.LogNormalLength(36, 0.6).sample(2000, rng), ref)
    assert same.ks_pvalue > 0.01 and abs(same.median_ratio - 1) < 0.08
    assert long.ks_pvalue < 1e-6 and long.median_ratio == pytest.approx(36 / 26, rel=0.08)
    assert long.wasserstein_log == pytest.approx(np.log(36 / 26), rel=0.25)


def test_sample_size_formulas():
    assert rq.n_to_detect_median_gap(26, 36, 0.5) == 38
    assert rq.n_for_median_tolerance(0.5, 1.10) == 167


def test_spec_features_separate_styles():
    dev = "why does the conv2d kernel stall on arm64 after the last merge?"
    spec = (
        "You are an expert engineer. Your task is to implement a kernel.\n"
        "- It must be thread safe.\n"
        "- Ensure the tests pass.\n"
        "- The interface should remain unchanged."
    )
    f_dev, f_spec = rq.spec_features(dev), rq.spec_features(spec)
    names = rq.SPEC_FEATURES
    assert f_spec[names.index("spec_words_per_100")] > f_dev[names.index("spec_words_per_100")]
    assert f_spec[names.index("list_lines")] == 3 and f_dev[names.index("question")] == 1


def test_logistic_auc_and_c2st():
    rng = np.random.default_rng(3)
    a, b = rng.normal(0, 1, (400, 3)), rng.normal(0, 1, (400, 3))
    assert rq.c2st_auc(a, b) == pytest.approx(0.5, abs=0.07)
    assert rq.c2st_auc(a, b + 2.0) > 0.95
    assert rq.auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == pytest.approx(0.75)


def test_classifier_acceptance_prefers_real_looking_items():
    acc = rq.classifier_acceptance(np.array([0.1, 0.5, 0.9]), cap_quantile=1.0)
    assert acc[0] == 1.0 and acc[0] > acc[1] > acc[2] > 0


def test_leak_report_identifiers_ngrams_numbers():
    deliverable = "static void fast_tiled_copy_v3(struct ctx *c) { copy_base(c); }"
    context = "void copy_base(struct ctx *c);"
    report = "speedup 3.41x, 12.7 ms"
    clean = rq.leak_report("make the copy path faster, copy_base is too slow on 4 cores", deliverable, context, report)
    assert not clean.leaks
    ident = rq.leak_report("speed it up using fast_tiled_copy_v3", deliverable, context, report)
    assert ident.leaked_identifiers == ("fast_tiled_copy_v3",)
    number = rq.leak_report("get a 3.41x speedup on the copy path", deliverable, context, report)
    assert number.leaked_numbers == ("3.41",)
    copied = rq.leak_report(
        "write static void fast tiled copy struct ctx c copy base c",
        "static void fast tiled copy struct ctx c copy base c",
        "",
    )
    assert copied.ngram_containment == pytest.approx(7 / 8)   # 8 prompt 5-grams, all but the one starting at "write"
    assert rq.identifiers("Linux CUDA vkCmdDispatch float32 plain") == {"vkCmdDispatch", "float32"}


def test_diversity_metrics():
    same = ["fix the ring buffer"] * 10
    varied = [
        f"{w} the {o}"
        for w, o in zip(
            "fix port profile tune review debug merge swap stop add".split(),
            "spinlock shader allocator kernel queue cache loop pool wheel walker".split(),
        )
    ]
    assert rq.distinct_n(same, 2) < rq.distinct_n(varied, 2)
    assert rq.opener_entropy_bits(same)[0] == 0.0 and rq.opener_entropy_bits(same)[1] == 1.0
    assert rq.opener_entropy_bits(varied)[0] == pytest.approx(np.log2(10))
    assert rq.vendi_score(rq.hashed_ngram_embeddings(same)) == pytest.approx(1.0, abs=1e-6)
    assert rq.vendi_score(rq.hashed_ngram_embeddings(varied)) > 5
    assert rq.vendi_score(np.eye(7)) == pytest.approx(7.0)


def test_near_duplicates_and_mmr():
    texts = [
        "fix the ring buffer overflow on arm64 today",
        "fix the ring buffer overflow on arm64 again",
        "port the vulkan compute shader to mobile gpus",
        "why does the page fault handler deadlock under load",
    ]
    labels = rq.near_duplicate_groups(texts, threshold=0.5)
    assert labels[0] == labels[1] and len(set(labels)) == 3
    assert rq.near_duplicate_rate(texts) == pytest.approx(0.25)
    emb = rq.hashed_ngram_embeddings(texts)
    picked = rq.mmr_select(emb, 3, trade_off=0.0)
    assert not {0, 1} <= set(picked)            # never both near-duplicates
    ent, kl = rq.category_coverage(["a", "a", "b", "c"], {"a": 0.5, "b": 0.25, "c": 0.25})
    assert ent == pytest.approx(1.5 / np.log2(3)) and kl == pytest.approx(0.0, abs=1e-12)


def test_filter_pipeline_removes_planted_defects():
    prompts = [
        "fix the ring buffer overflow on arm64 when the queue is full",
        "fix the ring buffer overflow on arm64 when the queue is empty",
        "speed it up using fast_tiled_copy_v3 please",
        "why does the page fault handler deadlock under contention with asan",
    ]
    deliverables = ["static void fast_tiled_copy_v3(void) {}"] * 4
    res = rq.filter_reverse_queries(
        prompts,
        deliverables,
        rq.LogNormalLength(11, 5.0),
        dup_threshold=0.5,
        rng=np.random.default_rng(0),
    )
    assert res.stage_counts["after_leak_filter"] == 3 and res.stage_counts["after_dedup"] == 2
    assert 2 not in res.kept


def test_short_prompts_deduplicate_cleanly():
    short_dups = ["fix build"] * 10
    assert rq.near_duplicate_rate(short_dups) == pytest.approx(0.9)
    res = rq.filter_reverse_queries(
        short_dups,
        [""] * 10,
        rq.LogNormalLength(2, 5.0),
        dup_threshold=0.5,
        rng=np.random.default_rng(0),
    )
    assert res.stage_counts["after_dedup"] == 1
    assert rq.near_duplicate_rate(["fix build", "run tests"]) == pytest.approx(0.0)
