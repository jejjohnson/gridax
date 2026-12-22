"""The flux limiters stay in the TVD region's box, at every array size."""

from __future__ import annotations

import pytest


noether = pytest.importorskip("noether")

import gridax


ANY_SIZE = {"r": "n"}


@noether.prove(noether.Bounded(lo=0.0, hi=1.0), shapes=ANY_SIZE)
def minmod(r):
    """0 ≤ φ(r) ≤ 1"""
    return gridax.minmod(r)


# Finished by hand in lean/Noether/Proofs/VanLeer.lean.
@noether.prove(noether.Bounded(lo=0.0, hi=2.0), shapes=ANY_SIZE)
def van_leer(r):
    """0 ≤ φ(r) ≤ 2"""
    return gridax.van_leer(r)


@noether.prove(noether.Bounded(lo=0.0, hi=2.0), shapes=ANY_SIZE)
def superbee(r):
    """0 ≤ φ(r) ≤ 2"""
    return gridax.superbee(r)


@noether.prove(noether.Bounded(lo=0.0, hi=2.0), shapes=ANY_SIZE)
def mc(r):
    """0 ≤ φ(r) ≤ 2"""
    return gridax.mc(r)


@noether.prove(
    noether.Bounded(lo=0.0, hi=1.0),
    shapes=ANY_SIZE,
    expect_fail=["superbee_below_one_bounded"],
)
def superbee_below_one(r):
    """False: φ(2) = 2."""
    return gridax.superbee(r)
