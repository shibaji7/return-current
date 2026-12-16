"""Named earth-model cases (Case A / B / C) and custom configurations."""
from __future__ import annotations

from dataclasses import dataclass

from .config import cases_config


@dataclass(frozen=True)
class EarthCase:
    """A two-layer earth: layer 1 (rho1, ohm-m) of thickness d (m) over a
    half-space of resistivity rho2 (ohm-m). Build one directly for a custom
    configuration, e.g. ``EarthCase("X", "My model", rho1=1.0, rho2=500.0, d=2e3)``."""

    name: str
    label: str
    rho1: float
    rho2: float
    d: float

    def __post_init__(self) -> None:
        if self.rho1 <= 0 or self.rho2 <= 0:
            raise ValueError(f"case {self.name}: resistivities must be positive")
        if self.d < 0:
            raise ValueError(f"case {self.name}: layer thickness must be non-negative")

    @property
    def is_uniform(self) -> bool:
        return self.rho1 == self.rho2

    @property
    def parameter_label(self) -> str:
        """Parameters as mathtext, e.g. "rho1/rho2 = 10/3000 ohm m, d = 10 km"."""
        if self.is_uniform:
            return rf"$\rho$ = {self.rho1:g} $\Omega$ m"
        return rf"$\rho_1/\rho_2$ = {self.rho1:g}/{self.rho2:g} $\Omega$ m, $d$ = {self.d / 1000:g} km"

    @property
    def legend_label(self) -> str:
        """Two-line legend entry: "A: label" then the parameters."""
        return f"{self.name}: {self.label}\n{self.parameter_label}"


_CASES = cases_config()["cases"]

CASE_A = EarthCase(**_CASES["A"])
CASE_B = EarthCase(**_CASES["B"])
CASE_C = EarthCase(**_CASES["C"])
CASES: dict[str, EarthCase] = {c.name: c for c in (CASE_A, CASE_B, CASE_C)}


def get_case(name: str) -> EarthCase:
    """Look up a named case ("A", "B" or "C", case-insensitive)."""
    try:
        return CASES[name.strip().upper()]
    except KeyError:
        raise KeyError(f"unknown case {name!r}; expected one of {sorted(CASES)}") from None


def all_cases() -> list[EarthCase]:
    return [CASE_A, CASE_B, CASE_C]
