"""SWUDI rank-selection and spectral-filter pins (hand-computed).

swudi_kept_rank and swudi_spectral_filter carry the TIES-soup lab's
documented math (participation-ratio rank, the WUDI gradient-flow soft
factor, the hard ASWUDI mask) with no direct tests until now. Every
expectation below is computed by hand from the docstrings:

- kept_rank with rank_ratio=r is ceil(r * d_in) clamped to [0, d_in];
  r must lie in (0, 1];
- ASWUDI (rank_ratio=None) keeps ceil((sum sqrt(lambda))^2 / sum lambda)
  — the participation ratio of sqrt(lambda) — and an all-zero spectrum
  keeps nothing;
- the filter multiplies the hard mask by (1 - exp(-t * lambda)); t=0
  therefore zeroes even kept directions; exp_time=None leaves the bare
  mask; a non-finite or negative t refuses; negative eigenvalues are
  clamped before any decision.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

spec = importlib.util.spec_from_file_location(
    "adapter_soup_lab", SCRIPTS / "adapter_soup_lab.py")
soup = importlib.util.module_from_spec(spec)
sys.modules["adapter_soup_lab"] = soup
spec.loader.exec_module(soup)


class KeptRankRatio(unittest.TestCase):
    def test_ceil_of_ratio_times_d_in(self):
        self.assertEqual(soup.swudi_kept_rank(torch.ones(10), 0.65), 7)
        self.assertEqual(soup.swudi_kept_rank(torch.ones(10), 0.2), 2)

    def test_full_ratio_keeps_everything(self):
        self.assertEqual(soup.swudi_kept_rank(torch.ones(6), 1.0), 6)

    def test_ratio_outside_open_closed_interval_refuses(self):
        for bad in (0.0, -0.5, 1.5, float("inf")):
            with self.assertRaisesRegex(ValueError, r"rank_ratio must be"):
                soup.swudi_kept_rank(torch.ones(4), bad)

    def test_empty_spectrum_keeps_zero(self):
        self.assertEqual(soup.swudi_kept_rank(torch.tensor([]), 0.5), 0)
        self.assertEqual(soup.swudi_kept_rank(torch.tensor([]), None), 0)


class KeptRankParticipationRatio(unittest.TestCase):
    def test_two_component_spectrum(self):
        # lambda=[4,1]: sqrt sum 3, ratio 9/5 = 1.8 -> ceil 2
        self.assertEqual(
            soup.swudi_kept_rank(torch.tensor([4.0, 1.0]), None), 2)

    def test_dominant_direction_keeps_two(self):
        # lambda=[100,1]: (10+1)^2 / 101 = 1.198 -> ceil 2
        self.assertEqual(
            soup.swudi_kept_rank(torch.tensor([100.0, 1.0]), None), 2)

    def test_uniform_spectrum_is_full_rank(self):
        # lambda=[1,1,1,1]: (2)^2 / 4 = 4 -> ceil 4
        self.assertEqual(
            soup.swudi_kept_rank(torch.ones(4), None), 4)

    def test_all_zero_spectrum_keeps_zero(self):
        self.assertEqual(soup.swudi_kept_rank(torch.zeros(5), None), 0)

    def test_negative_eigenvalues_clamp_before_the_decision(self):
        # [-1, 4] behaves as [0, 4]: (2)^2 / 4 = 1 -> ceil 1
        self.assertEqual(
            soup.swudi_kept_rank(torch.tensor([-1.0, 4.0]), None), 1)

    def test_keep_is_clamped_to_d_in(self):
        # ratio 2.0 would exceed d_in if the clamp were missing
        self.assertEqual(soup.swudi_kept_rank(torch.ones(3), 1.0), 3)


class SpectralFilter(unittest.TestCase):
    def test_hard_only_mask_with_ratio(self):
        h = soup.swudi_spectral_filter(
            torch.tensor([4.0, 1.0, 0.25]), exp_time=None, rank_ratio=0.34)
        expected = torch.tensor([1.0, 1.0, 0.0])  # ceil(0.34*3) = 2
        self.assertTrue(torch.equal(h, expected))

    def test_soft_factor_stops_the_wudi_flow_at_t(self):
        lam = torch.tensor([4.0, 1.0])
        h = soup.swudi_spectral_filter(lam, exp_time=0.1, rank_ratio=1.0)
        want = 1.0 - torch.exp(-0.1 * lam.to(torch.float64))
        self.assertTrue(torch.allclose(h, want))

    def test_zero_time_zeroes_even_kept_directions(self):
        h = soup.swudi_spectral_filter(
            torch.tensor([4.0, 1.0]), exp_time=0.0, rank_ratio=1.0)
        self.assertEqual(float(h.abs().sum()), 0.0)

    def test_aswudi_hard_mask_uses_participation_rank(self):
        h = soup.swudi_spectral_filter(
            torch.tensor([4.0, 1.0]), exp_time=None, rank_ratio=None)
        # kept_rank(None) = 2 -> full mask
        self.assertTrue(torch.equal(h, torch.ones(2)))

    def test_negative_eigenvalues_are_clamped(self):
        h = soup.swudi_spectral_filter(
            torch.tensor([-2.0, 4.0]), exp_time=0.1, rank_ratio=None)
        self.assertEqual(float(h[0]), 0.0)  # clamped lambda zero -> soft 0

    def test_non_finite_or_negative_time_refuses(self):
        for bad in (-1.0, float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "exp_time must be"):
                soup.swudi_spectral_filter(
                    torch.ones(2), exp_time=bad, rank_ratio=1.0)


if __name__ == "__main__":
    unittest.main()
