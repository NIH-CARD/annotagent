"""Evaluation harness: gold-set sampling and scoring."""

ALLOWED_LABELS = ("correct", "wrong_type", "wrong_id", "not_entity")
STRATA = ("resource_collision", "hgnc_ambiguous", "hgnc_unambiguous", "no_hgnc_match")
