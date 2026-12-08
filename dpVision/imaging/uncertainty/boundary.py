"""Oszacowanie niepewnosci polozenia granicy kostnej."""

from dataclasses import dataclass

import numpy as np

from ..boundary.estimation import (
    GradientBoundaryResult,
    detect_boundary_gradient,
    fit_sigmoid_boundary,
)
from ..boundary.profiles import BoundaryProfile
from ..boundary.config import BoundaryAnalysisConfig


@dataclass
class UncertaintyResult:
    """Statystyki rozkladu oszacowanej pozycji granicy w milimetrach."""

    boundary_mean: float
    boundary_sd: float
    boundary_p025: float
    boundary_p975: float
    noise_sigma: float = np.nan
    n_realizations: int = 0
    n_valid: int = 0
    method: str = ""
    valid: bool = False
    valid_fraction: float = np.nan
    fit_residual_sigma: float = np.nan


def _validate_profile(profile):
    """Sprawdz minimalny kontrakt profilu przed estymacja."""
    if not isinstance(profile, BoundaryProfile):
        raise TypeError("profile must be a BoundaryProfile.")
    s = np.asarray(profile.s, dtype=float)
    values = np.asarray(profile.I, dtype=float)
    derivative = np.asarray(profile.dIds, dtype=float)
    if s.ndim != 1 or values.ndim != 1 or derivative.ndim != 1:
        raise ValueError("profile arrays must be one-dimensional.")
    if not (s.size == values.size == derivative.size) or s.size < 3:
        raise ValueError("profile arrays must have the same length and at least 3 samples.")
    if not (np.all(np.isfinite(s)) and np.all(np.isfinite(values))
            and np.all(np.isfinite(derivative))):
        raise ValueError("profile arrays must contain finite values.")
    return s, values, derivative


def _mad(values):
    """Zwraca odchylenie standardowe dla normalnego szumu z MAD."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return np.nan
    median = np.median(values)
    return float(1.4826 * np.median(np.abs(values - median)))


def _noise_components(profile, position, plateau_width_mm=0.8,
                      transition_exclusion_mm=0.2, sigmoid_result=None):
    """Return primary local plateau noise and optional fit-residual noise."""
    s, values, _ = _validate_profile(profile)
    position = float(position)
    plateau_width_mm = float(plateau_width_mm)
    transition_exclusion_mm = float(transition_exclusion_mm)
    left = values[(s >= position - transition_exclusion_mm - plateau_width_mm)
                  & (s <= position - transition_exclusion_mm)]
    right = values[(s >= position + transition_exclusion_mm)
                   & (s <= position + transition_exclusion_mm + plateau_width_mm)]
    estimates = [_mad(part) for part in (left, right) if part.size >= 3]
    plateau_noise = (float(np.sqrt(np.mean(np.square(estimates))))
                     if estimates else np.nan)
    residual_noise = np.nan
    if sigmoid_result is not None and sigmoid_result.valid:
        local = ((s >= sigmoid_result.fit_window_start_mm)
                 & (s <= sigmoid_result.fit_window_end_mm))
        if np.count_nonzero(local) >= 5:
            exponent = np.clip(
                (s[local] - sigmoid_result.position_mm) / sigmoid_result.width_mm,
                -700.0, 700.0,
            )
            fitted = sigmoid_result.outside_level + (
                sigmoid_result.inside_level - sigmoid_result.outside_level
            ) / (1.0 + np.exp(exponent))
            residual_noise = _mad(values[local] - fitted)
    return plateau_noise, residual_noise


def _plateau_noise(profile, boundary, plateau_width_mm=0.8,
                   transition_exclusion_mm=0.2, sigmoid_result=None):
    """Estimate the primary noise from local plateaus only.

    This compatibility helper intentionally never substitutes fit residuals
    for the primary ``noise_sigma``.
    """
    position = getattr(boundary, "boundary_shift_mm", boundary)
    plateau_noise, _ = _noise_components(
        profile, position, plateau_width_mm, transition_exclusion_mm,
        sigmoid_result,
    )
    return plateau_noise


def _result(boundaries, noise_sigma, method, n_requested,
            min_valid_fraction=0.5):
    """Zbuduj wynik z poprawnych realizacji Monte Carlo."""
    boundaries = np.asarray(boundaries, dtype=float)
    boundaries = boundaries[np.isfinite(boundaries)]
    if boundaries.size == 0:
        return UncertaintyResult(
            np.nan, np.nan, np.nan, np.nan, float(noise_sigma),
            int(n_requested), 0, method, False, 0.0, np.nan,
        )
    valid_fraction = float(boundaries.size / max(int(n_requested), 1))
    statistically_stable = boundaries.size >= 2
    return UncertaintyResult(
        boundary_mean=float(np.mean(boundaries)),
        boundary_sd=float(np.std(boundaries, ddof=1)) if boundaries.size > 1 else 0.0,
        boundary_p025=float(np.percentile(boundaries, 2.5)),
        boundary_p975=float(np.percentile(boundaries, 97.5)),
        noise_sigma=float(noise_sigma),
        n_realizations=int(n_requested),
        n_valid=int(boundaries.size),
        method=method,
        valid=bool(statistically_stable and valid_fraction >= float(min_valid_fraction)),
        valid_fraction=valid_fraction,
    )


def estimate_boundary_uncertainty_analytic(profile, gradient_result=None,
                                           sigmoid_result=None, config=None):
    """Oszacuj sigma pozycji z relacji ``sigma_I / |dI/ds|``.

    Poziom szumu jest wyznaczany osobno na plateau po obu stronach granicy
    przez MAD, a nastepnie laczony jako RMS. Wynik ma postac
    ``UncertaintyResult`` z degenerate rozkladem analitycznym.
    """
    _validate_profile(profile)
    if config is not None and not isinstance(config, BoundaryAnalysisConfig):
        raise TypeError("config must be a BoundaryAnalysisConfig.")
    config = config or BoundaryAnalysisConfig()
    if gradient_result is None:
        gradient_result = detect_boundary_gradient(profile, config=config)
    if not isinstance(gradient_result, GradientBoundaryResult):
        raise TypeError("gradient_result must be a GradientBoundaryResult.")
    if not gradient_result.valid or not np.isfinite(gradient_result.gradient_peak):
        return _result([], np.nan, "analytic", 0)
    if sigmoid_result is not None and sigmoid_result.valid:
        nominal_position = float(sigmoid_result.position_mm)
        slope = float(sigmoid_result.contrast) / (4.0 * float(sigmoid_result.width_mm))
        if not np.isfinite(slope) or abs(slope) <= 1e-12:
            return _result([], np.nan, "analytic", 0)
        noise, residual_noise = _noise_components(
            profile, nominal_position, config.plateau_width_mm,
            config.transition_exclusion_mm, sigmoid_result,
        )
        slope = abs(slope)
    else:
        nominal_position = float(gradient_result.boundary_shift_mm)
        slope = abs(float(gradient_result.gradient_peak))
        noise, residual_noise = _noise_components(
            profile, nominal_position, config.plateau_width_mm,
            config.transition_exclusion_mm,
        )
    sigma_position = noise / slope
    if not np.isfinite(noise) or not np.isfinite(sigma_position):
        return _result([], noise, "analytic", 0)
    position = nominal_position
    return UncertaintyResult(
        position, float(sigma_position), position - 1.96 * sigma_position,
        position + 1.96 * sigma_position, float(noise), 1, 1, "analytic", True,
        1.0, float(residual_noise),
    )


def estimate_boundary_uncertainty(profile, gradient_result=None,
                                  sigmoid_result=None, config=None):
    """Alias dla analitycznego estymatora niepewnosci granicy."""
    return estimate_boundary_uncertainty_analytic(
        profile, gradient_result, sigmoid_result, config
    )


def estimate_boundary_uncertainty_mc(
    profile, noise_sigma=None, n_realizations=None, boundary_method="sigmoid",
    random_state=0, config=None, gradient_result=None, sigmoid_result=None,
):
    """Run a noise perturbation / sensitivity analysis for one profile.

    ``boundary_method`` przyjmuje ``sigmoid`` albo ``gradient``. Realizacje,
    dla ktorych detektor lub fit nie jest wiarygodny, sa pomijane i zliczane
    w polu ``n_valid``.
    """
    _validate_profile(profile)
    if config is not None and not isinstance(config, BoundaryAnalysisConfig):
        raise TypeError("config must be a BoundaryAnalysisConfig.")
    config = config or BoundaryAnalysisConfig()
    if n_realizations is None:
        n_realizations = config.mc_realizations
    n_realizations = int(n_realizations)
    reference = gradient_result or detect_boundary_gradient(profile, config=config)
    if not reference.valid:
        if noise_sigma is None:
            noise_sigma = np.nan
        return _result([], float(noise_sigma), "noise_perturbation", n_realizations,
                       config.min_valid_fraction)
    nominal_position = (float(sigmoid_result.position_mm)
                        if sigmoid_result is not None and sigmoid_result.valid
                        else float(reference.boundary_shift_mm))
    if noise_sigma is None:
        noise_sigma, _ = _noise_components(
            profile, nominal_position, config.plateau_width_mm,
            config.transition_exclusion_mm, sigmoid_result,
        )
    noise_sigma = float(noise_sigma)
    if not np.isfinite(noise_sigma) or noise_sigma < 0:
        raise ValueError("noise_sigma must be finite and non-negative.")
    if n_realizations < 1:
        raise ValueError("n_realizations must be positive.")
    if boundary_method not in {"sigmoid", "gradient"}:
        raise ValueError("boundary_method must be 'sigmoid' or 'gradient'.")

    rng = np.random.default_rng(random_state)
    boundaries = []
    # Profil moze zawierac wiecej niz jedna krawedz. Realizacja, ktora
    # wybiera odlegly pik po dodaniu szumu, nie opisuje niepewnosci badanej
    # granicy i powinna zostac odrzucona.
    reference_position = nominal_position
    # Keep perturbations inside the local detector neighbourhood, while still
    # allowing a noisy realization to move farther than four samples.
    max_edge_deviation = max(
        0.4, 0.5 * float(config.search_window_mm),
        4.0 * float(np.median(np.diff(profile.s))),
    )
    for noisy_values in (
        np.asarray(profile.I, dtype=float)
        + rng.normal(0.0, noise_sigma, size=len(profile.I))
        for _ in range(n_realizations)
    ):
        noisy_profile = BoundaryProfile(
            s=np.asarray(profile.s).copy(),
            I=noisy_values,
            dIds=np.gradient(noisy_values, profile.s),
        )
        gradient = detect_boundary_gradient(noisy_profile, config=config)
        if not gradient.valid:
            continue
        if abs(gradient.boundary_shift_mm - reference_position) > max_edge_deviation:
            continue
        if boundary_method == "gradient":
            boundaries.append(gradient.boundary_shift_mm)
            continue
        sigmoid = fit_sigmoid_boundary(noisy_profile, gradient, config=config)
        if sigmoid.valid:
            boundaries.append(sigmoid.position_mm)
    return _result(
        boundaries, noise_sigma, "noise_perturbation", n_realizations,
        config.min_valid_fraction,
    )


__all__ = [
    "UncertaintyResult",
    "estimate_boundary_uncertainty",
    "estimate_boundary_uncertainty_analytic",
    "estimate_boundary_uncertainty_mc",
]
