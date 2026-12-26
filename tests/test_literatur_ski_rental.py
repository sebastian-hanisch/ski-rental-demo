"""Literatur-Referenzwerte (ORACLE-PLAYBOOK §5.1).

Gelesen (2026-12-26):

- Karlin, Manasse, McGeoch, Owicki: *Competitive randomized algorithms for non-uniform problems*, SODA 1990, 301–309. Theorem 7 (Spin-Block, stetige Zeit,
  Kosten C für das Blockieren): das Zufallsverfahren mit der Dichte e^(t/C) / ((e − 1) C) auf [0, C] ist e/(e − 1)-wettbewerbsfähig, und das ist gegen den
  Gegner, der die Ziehung nicht kennt, nicht zu unterbieten.
- MIT 6.046, Recitation Notes „Competitive Analysis“ (3. November 2006): die beste deterministische Regel kauft am Tag B und hat den Faktor 2 − 1/B."""

import math

import pytest

import ski_algorithm as A


def test_limit_of_the_randomized_ratio_is_e_over_e_minus_one():
    assert A.E_OVER_E_MINUS_1 == pytest.approx(1.5820, abs=5e-5)         # e/(e−1) ≈ 1,58 (Karlin u. a., Kurzfassung der Arbeit)
    assert A.random_guarantee(200000) == pytest.approx(math.e / (math.e - 1), rel=1e-5)


def test_karlin_probabilities_match_the_published_density_for_large_b():
    b = 5000
    p = A.karlin(b)
    for d in (1, 1000, 4000, 5000):
        density = math.exp(d / b) / ((math.e - 1) * b)                    # Theorem 7 (SODA 1990) mit C = B
        assert p[d - 1] == pytest.approx(density, rel=2e-3)               # Abweichung von der Ordnung 1/(2B)


def test_deterministic_factor_two_is_the_limit():
    assert A.det_guarantee(10**6) == pytest.approx(2.0, abs=2e-6)
    assert all(A.det_guarantee(b) < 2.0 for b in range(2, 1000))
