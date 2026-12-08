"""Shared parameters for local TMJ boundary analysis."""

from dataclasses import dataclass
from typing import Optional
import math


@dataclass
class BoundaryAnalysisConfig:
    """One parameter set shared by profiling, detection, uncertainty, and QC."""

    profile_range_mm: float = 3.0
    profile_step_mm: float = 0.1
    search_window_mm: float = 1.5
    plateau_width_mm: float = 0.8
    transition_exclusion_mm: float = 0.2
    min_contrast: float = 100.0
    fit_half_window_mm: float = 0.8
    max_position_deviation_mm: float = 0.5
    expected_direction: str = "bone_to_outside"
    low_contrast_threshold: float = 150.0
    low_gradient_threshold: float = 100.0
    wide_transition_threshold_mm: float = 1.5
    window_edge_margin_mm: float = 0.2
    ambiguous_contrast_threshold: float = 100.0
    min_cnr: float = 3.0
    high_uncertainty_mm: float = 0.5
    mc_realizations: int = 100
    min_valid_fraction: float = 0.5
    classification_ambiguity_mm: float = 0.5
    classification_min_confidence: float = 0.05
    articular_dot_threshold: float = 0.0
    articular_max_distance_mm: float | None = None
    detailed_spacing_voxels: float = 1.5
    detailed_spacing_mm: Optional[float] = None
    max_edge_shift_ratio: float = 2.0
    refinement_regularize_displacement: bool = True
    refinement_regularization_lambda: float = 0.25
    refinement_regularization_iterations: int = 1
    refinement_max_backtracking_steps: int = 6
    refinement_backtracking_factor: float = 0.5
    refinement_flip_cos_threshold: float = 0.0
    refinement_min_area_ratio: float = 0.15
    refinement_max_area_ratio: float = 4.0
    refinement_min_edge_ratio: float = 0.4
    refinement_max_edge_ratio: float = 2.5
    refinement_absolute_area_epsilon_mm2: float = 1e-12

    def __post_init__(self):
        """Reject invalid settings before they reach numerical routines."""
        positive = (
            "profile_range_mm", "profile_step_mm", "search_window_mm",
            "plateau_width_mm", "fit_half_window_mm",
            "max_position_deviation_mm", "high_uncertainty_mm",
            "detailed_spacing_voxels", "max_edge_shift_ratio",
            "refinement_min_area_ratio", "refinement_max_area_ratio",
            "refinement_min_edge_ratio", "refinement_max_edge_ratio",
            "refinement_absolute_area_epsilon_mm2",
        )
        non_negative = (
            "transition_exclusion_mm", "min_contrast", "low_contrast_threshold",
            "low_gradient_threshold",
            "wide_transition_threshold_mm", "window_edge_margin_mm",
            "ambiguous_contrast_threshold", "min_cnr",
            "classification_ambiguity_mm",
        )
        for name in positive:
            value = float(getattr(self, name))
            if not math.isfinite(value) or not value > 0:
                raise ValueError(f"{name} must be positive.")
        for name in non_negative:
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be non-negative.")
        if self.detailed_spacing_mm is not None and (
                not math.isfinite(float(self.detailed_spacing_mm))
                or float(self.detailed_spacing_mm) <= 0):
            raise ValueError("detailed_spacing_mm must be positive when provided.")
        if self.articular_max_distance_mm is not None and (
                not math.isfinite(float(self.articular_max_distance_mm))
                or float(self.articular_max_distance_mm) <= 0):
            raise ValueError("articular_max_distance_mm must be positive when provided.")
        if not -1.0 <= float(self.articular_dot_threshold) <= 1.0:
            raise ValueError("articular_dot_threshold must be in [-1, 1].")
        if not 0.0 <= float(self.classification_min_confidence) <= 1.0:
            raise ValueError("classification_min_confidence must be in [0, 1].")
        if not 0.0 <= float(self.refinement_regularization_lambda) <= 1.0:
            raise ValueError("refinement_regularization_lambda must be in [0, 1].")
        if int(self.refinement_regularization_iterations) < 0:
            raise ValueError("refinement_regularization_iterations must be non-negative.")
        if int(self.refinement_max_backtracking_steps) < 1:
            raise ValueError("refinement_max_backtracking_steps must be positive.")
        if not 0.0 < float(self.refinement_backtracking_factor) < 1.0:
            raise ValueError("refinement_backtracking_factor must be in (0, 1).")
        if not -1.0 <= float(self.refinement_flip_cos_threshold) <= 1.0:
            raise ValueError("refinement_flip_cos_threshold must be in [-1, 1].")
        if self.refinement_min_area_ratio >= self.refinement_max_area_ratio:
            raise ValueError("refinement area-ratio bounds must be ordered.")
        if self.refinement_min_edge_ratio >= self.refinement_max_edge_ratio:
            raise ValueError("refinement edge-ratio bounds must be ordered.")
        if self.expected_direction not in {"bone_to_outside", "outside_to_bone"}:
            raise ValueError("expected_direction is not supported.")
        if int(self.mc_realizations) < 1:
            raise ValueError("mc_realizations must be positive.")
        if (not math.isfinite(float(self.min_valid_fraction))
                or not 0 < float(self.min_valid_fraction) <= 1):
            raise ValueError("min_valid_fraction must be in (0, 1].")


__all__ = ["BoundaryAnalysisConfig"]
