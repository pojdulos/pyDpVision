"""Detekcja granicy kostnej na podstawie profilu intensywności."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit

from .profiles import BoundaryProfile
from .config import BoundaryAnalysisConfig


@dataclass
class GradientBoundaryResult:
    """Wynik prostego detektora gradientowego."""

    boundary_shift_mm: float
    gradient_peak: float
    inside_mean: float
    outside_mean: float
    contrast: float
    valid: bool


@dataclass
class SigmoidBoundaryResult:
    """Wynik lokalnego dopasowania sigmoidy do granicy."""

    position_mm: float
    width_mm: float
    contrast: float
    gradient_peak: float
    rmse: float
    fit_range_mm: float
    valid: bool
    fit_window_start_mm: float = np.nan
    fit_window_end_mm: float = np.nan
    outside_level: float = np.nan
    inside_level: float = np.nan
    reason: str = ""


def _invalid_result():
    """Utworz wynik dla profilu, dla ktorego nie mozna wskazac granicy."""
    return GradientBoundaryResult(
        boundary_shift_mm=np.nan,
        gradient_peak=np.nan,
        inside_mean=np.nan,
        outside_mean=np.nan,
        contrast=np.nan,
        valid=False,
    )


def _validate_profile(profile):
    """Sprawdz profil przed wykonaniem obliczen numerycznych."""
    if not isinstance(profile, BoundaryProfile):
        raise TypeError("profile must be a BoundaryProfile.")

    positions = np.asarray(profile.s, dtype=float)
    values = np.asarray(profile.I, dtype=float)
    derivatives = np.asarray(profile.dIds, dtype=float)
    if positions.ndim != 1 or values.ndim != 1 or derivatives.ndim != 1:
        raise ValueError("profile arrays must be one-dimensional.")
    if not (positions.size == values.size == derivatives.size):
        raise ValueError("profile arrays must have the same length.")
    if positions.size < 3:
        raise ValueError("profile must contain at least three samples.")
    if not (
        np.all(np.isfinite(positions))
        and np.all(np.isfinite(values))
        and np.all(np.isfinite(derivatives))
    ):
        raise ValueError("profile arrays must contain finite values.")
    if np.any(np.diff(positions) <= 0):
        raise ValueError("profile.s must be strictly increasing.")
    return positions, values, derivatives


def detect_boundary_gradient(
    profile: BoundaryProfile,
    search_window_mm=None,
    min_contrast=None,
    expected_direction=None,
    plateau_width_mm=None,
    transition_exclusion_mm=None,
    config=None,
) -> GradientBoundaryResult:
    """Znajdz granice jako maksimum bezwzglednej pochodnej profilu.

    Dodatni kierunek osi ``profile.s`` jest traktowany jako kierunek normalnej.
    Dla ``bone_to_outside`` oczekiwany jest spadek intensywności w tym kierunku,
    a dla ``outside_to_bone`` jej wzrost. Srednie sa liczone w lokalnych oknach
    plateau po obu stronach przejscia, z pominieciem jego bezposredniego
    otoczenia. ``min_contrast`` jest heurystyka dla danego zbioru danych, a nie
    uniwersalnym progiem fizycznym.

    Parametry
    ----------
    profile : BoundaryProfile
        Profil intensywnosci wzdluz normalnej.
    search_window_mm : float
        Polowa okna wyszukiwania wokol ``s=0``.
    min_contrast : float
        Heurystyczna minimalna wartosc kontrastu intensywnosci.
    expected_direction : {"bone_to_outside", "outside_to_bone"}
        Oczekiwany kierunek zmiany intensywnosci.
    plateau_width_mm : float
        Szerokosc lokalnego okna uzytego do obliczenia srednich.
    transition_exclusion_mm : float
        Odleglosc od granicy wykluczona z obu srednich.
    """
    positions, values, derivatives = _validate_profile(profile)
    if config is not None and not isinstance(config, BoundaryAnalysisConfig):
        raise TypeError("config must be a BoundaryAnalysisConfig.")
    config = config or BoundaryAnalysisConfig()
    search_window_mm = config.search_window_mm if search_window_mm is None else search_window_mm
    min_contrast = config.min_contrast if min_contrast is None else min_contrast
    expected_direction = config.expected_direction if expected_direction is None else expected_direction
    plateau_width_mm = config.plateau_width_mm if plateau_width_mm is None else plateau_width_mm
    transition_exclusion_mm = (config.transition_exclusion_mm
                               if transition_exclusion_mm is None
                               else transition_exclusion_mm)

    search_window_mm = float(search_window_mm)
    min_contrast = float(min_contrast)
    if not np.isfinite(search_window_mm) or search_window_mm <= 0:
        raise ValueError("search_window_mm must be a finite positive number.")
    if not np.isfinite(min_contrast) or min_contrast < 0:
        raise ValueError("min_contrast must be a finite non-negative number.")
    plateau_width_mm = float(plateau_width_mm)
    transition_exclusion_mm = float(transition_exclusion_mm)
    if not np.isfinite(plateau_width_mm) or plateau_width_mm <= 0:
        raise ValueError("plateau_width_mm must be a finite positive number.")
    if not np.isfinite(transition_exclusion_mm) or transition_exclusion_mm < 0:
        raise ValueError(
            "transition_exclusion_mm must be a finite non-negative number."
        )
    if expected_direction not in {"bone_to_outside", "outside_to_bone"}:
        raise ValueError(
            "expected_direction must be 'bone_to_outside' or 'outside_to_bone'."
        )

    in_window = np.abs(positions) <= search_window_mm
    if not np.any(in_window):
        return _invalid_result()

    candidates = np.flatnonzero(in_window)
    expected_sign = -1.0 if expected_direction == "bone_to_outside" else 1.0
    candidates = candidates[derivatives[candidates] * expected_sign > 0]
    if candidates.size == 0:
        return _invalid_result()
    peak_index = candidates[np.argmax(np.abs(derivatives[candidates]))]
    signed_gradient = derivatives[peak_index]

    boundary = positions[peak_index]
    inner_edge = boundary - transition_exclusion_mm
    outer_edge = inner_edge - plateau_width_mm
    inside_mask = (positions >= outer_edge) & (positions <= inner_edge)
    inner_edge = boundary + transition_exclusion_mm
    outer_edge = inner_edge + plateau_width_mm
    outside_mask = (positions >= inner_edge) & (positions <= outer_edge)
    if expected_direction == "outside_to_bone":
        inside_mask, outside_mask = outside_mask, inside_mask
    if np.count_nonzero(inside_mask) < 2 or np.count_nonzero(outside_mask) < 2:
        return _invalid_result()

    inside_mean = float(np.mean(values[inside_mask]))
    outside_mean = float(np.mean(values[outside_mask]))
    contrast = inside_mean - outside_mean
    gradient_peak = float(abs(signed_gradient))
    valid = bool(contrast >= min_contrast)

    return GradientBoundaryResult(
        boundary_shift_mm=float(positions[peak_index]),
        gradient_peak=gradient_peak,
        inside_mean=inside_mean,
        outside_mean=outside_mean,
        contrast=float(contrast),
        valid=valid,
    )


def _sigmoid(s, outside, inside, position, width):
    """Model lokalnej granicy bone-to-outside, malejacej w kierunku +s."""
    exponent = np.clip((s - position) / width, -700.0, 700.0)
    return outside + (inside - outside) / (1.0 + np.exp(exponent))


def _invalid_sigmoid_result(fit_half_window_mm, reason="",
                            fit_window_start=np.nan, fit_window_end=np.nan):
    """Utworz wynik fitu, ktory nie spelnil kryteriow jakosci."""
    return SigmoidBoundaryResult(
        position_mm=np.nan,
        width_mm=np.nan,
        contrast=np.nan,
        gradient_peak=np.nan,
        rmse=np.nan,
        fit_range_mm=float(fit_half_window_mm),
        valid=False,
        fit_window_start_mm=float(fit_window_start),
        fit_window_end_mm=float(fit_window_end),
        reason=str(reason),
    )


def fit_sigmoid_boundary(
    profile: BoundaryProfile,
    initial_guess: GradientBoundaryResult,
    fit_half_window_mm=None,
    min_contrast=None,
    max_position_deviation_mm=None,
    config=None,
) -> SigmoidBoundaryResult:
    """Dopasuj sigmoid tylko w lokalnym otoczeniu granicy gradientowej.

    Pozycja sigmoidy jest ograniczona do sasiedztwa wyniku detektora
    gradientowego. Ograniczenie to zapobiega dopasowaniu do innej krawedzi,
    gdy dalsza czesc profilu zawiera dodatkowa strukture anatomiczna.
    Model zaklada kierunek ``bone_to_outside`` zgodny z detektorem z etapu 4.
    """
    positions, values, derivatives = _validate_profile(profile)
    if config is not None and not isinstance(config, BoundaryAnalysisConfig):
        raise TypeError("config must be a BoundaryAnalysisConfig.")
    config = config or BoundaryAnalysisConfig()
    fit_half_window_mm = config.fit_half_window_mm if fit_half_window_mm is None else fit_half_window_mm
    min_contrast = config.min_contrast if min_contrast is None else min_contrast
    max_position_deviation_mm = (config.max_position_deviation_mm
                                 if max_position_deviation_mm is None
                                 else max_position_deviation_mm)
    if not isinstance(initial_guess, GradientBoundaryResult):
        raise TypeError("initial_guess must be a GradientBoundaryResult.")

    fit_half_window_mm = float(fit_half_window_mm)
    min_contrast = float(min_contrast)
    max_position_deviation_mm = float(max_position_deviation_mm)
    if (
        not np.isfinite(fit_half_window_mm)
        or fit_half_window_mm <= 0
        or not np.isfinite(min_contrast)
        or min_contrast < 0
        or not np.isfinite(max_position_deviation_mm)
        or max_position_deviation_mm <= 0
    ):
        raise ValueError("fit parameters must be finite and positive.")

    if not initial_guess.valid or not np.isfinite(initial_guess.boundary_shift_mm):
        return _invalid_sigmoid_result(
            fit_half_window_mm, "gradient boundary invalid"
        )

    initial_position = float(initial_guess.boundary_shift_mm)
    local = np.abs(positions - initial_position) <= fit_half_window_mm + 1e-8
    if np.count_nonzero(local) < 5:
        return _invalid_sigmoid_result(fit_half_window_mm, "too few samples")

    local_s = positions[local]
    local_i = values[local]
    local_d = derivatives[local]
    local_left = float(local_s[0])
    local_right = float(local_s[-1])
    margin = max(0.1 * fit_half_window_mm, 1.5 * np.median(np.diff(local_s)))
    if initial_position - fit_half_window_mm < positions[0] - 1e-7:
        return _invalid_sigmoid_result(
            fit_half_window_mm, "fit window outside profile", local_left, local_right
        )
    if initial_position + fit_half_window_mm > positions[-1] + 1e-7:
        return _invalid_sigmoid_result(
            fit_half_window_mm, "fit window outside profile", local_left, local_right
        )

    contrast_guess = float(initial_guess.contrast)
    if not np.isfinite(contrast_guess) or contrast_guess < min_contrast:
        return _invalid_sigmoid_result(
            fit_half_window_mm, "contrast too low", local_left, local_right
        )
    width_guess = contrast_guess / max(4.0 * float(initial_guess.gradient_peak), 1e-12)
    width_guess = float(np.clip(width_guess, 0.03, 0.25 * fit_half_window_mm))
    data_span = max(float(np.ptp(local_i)), contrast_guess, min_contrast)
    level_lower = float(np.min(local_i) - data_span)
    level_upper = float(np.max(local_i) + data_span)
    position_lower = max(local_left + margin, initial_position - max_position_deviation_mm)
    position_upper = min(local_right - margin, initial_position + max_position_deviation_mm)
    width_lower = 0.01
    width_upper = 0.49 * fit_half_window_mm
    if position_lower >= position_upper or width_lower >= width_upper:
        return _invalid_sigmoid_result(
            fit_half_window_mm, "position deviation too large", local_left, local_right
        )

    try:
        parameters, _ = curve_fit(
            _sigmoid,
            local_s,
            local_i,
            p0=[initial_guess.outside_mean, initial_guess.inside_mean,
               initial_position, width_guess],
            bounds=(
                [level_lower, level_lower, position_lower, width_lower],
                [level_upper, level_upper, position_upper, width_upper],
            ),
            maxfev=4000,
        )
    except (RuntimeError, ValueError, FloatingPointError):
        return _invalid_sigmoid_result(
            fit_half_window_mm, "fit failed", local_left, local_right
        )

    outside, inside, position, width = map(float, parameters)
    fitted = _sigmoid(local_s, outside, inside, position, width)
    rmse = float(np.sqrt(np.mean((fitted - local_i) ** 2)))
    fitted_contrast = inside - outside
    gradient_peak = float(np.max(np.abs(local_d)))
    reason = ""
    if not np.isfinite(parameters).all() or not np.isfinite(rmse):
        reason = "non-finite fit parameters"
    elif width <= 0.01:
        reason = "transition too narrow"
    elif width >= width_upper:
        reason = "transition too wide"
    elif not position_lower < position < position_upper:
        reason = "position too close to window edge"
    elif fitted_contrast < min_contrast:
        reason = "contrast too low"
    elif inside <= outside:
        reason = "wrong direction"
    elif rmse > 0.20 * fitted_contrast:
        reason = "RMSE too high"
    valid = not reason
    return SigmoidBoundaryResult(
        position_mm=position,
        width_mm=width,
        contrast=float(fitted_contrast),
        gradient_peak=gradient_peak,
        rmse=rmse,
        fit_range_mm=fit_half_window_mm,
        valid=bool(valid),
        fit_window_start_mm=local_left,
        fit_window_end_mm=local_right,
        outside_level=outside,
        inside_level=inside,
        reason=reason,
    )


__all__ = [
    "GradientBoundaryResult",
    "SigmoidBoundaryResult",
    "detect_boundary_gradient",
    "fit_sigmoid_boundary",
]
