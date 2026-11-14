"""Skill prediction from co-occurrence counts, with a frequency baseline."""

from .data import (
    AMBIGUOUS_ALIASES,
    EXCLUDED_CANONICAL_SKILLS,
    PreparedDataset,
    build_dataset,
    load_prepared_dataset,
    save_prepared_dataset,
)
from .evaluate import compare_models, evaluate_model
from .models import CooccurrenceModel, FrequencyBaseline, SkillPredictorBundle, model_from_dict

__all__ = [
    "AMBIGUOUS_ALIASES",
    "EXCLUDED_CANONICAL_SKILLS",
    "PreparedDataset",
    "build_dataset",
    "load_prepared_dataset",
    "save_prepared_dataset",
    "FrequencyBaseline",
    "CooccurrenceModel",
    "SkillPredictorBundle",
    "model_from_dict",
    "evaluate_model",
    "compare_models",
]
