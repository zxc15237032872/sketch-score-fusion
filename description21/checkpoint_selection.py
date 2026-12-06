"""The user-defined epoch criterion; shared by training and notebook summaries."""
from __future__ import annotations

import math
from numbers import Real


ATTRIBUTES = ('artistic_infectivity', 'composition', 'details_and_texture', 'light', 'structure')
QWK_KEY = 'Val_Avg_Attr_QWK'
SROCC_KEY = 'Val_Image_Total_SROCC'
SCORE_KEY = 'Val_Selection_Score'
SELECTION_RULE = f'{QWK_KEY} + {SROCC_KEY}'


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def with_selection_metrics(metrics):
    """Recompute the sum, preferring all five native SGIN ordinal QWK values."""
    result = dict(metrics)
    result.pop(SCORE_KEY, None)  # A saved sum cannot override its components.
    keys = [f'Val_SGIN_Ordinal_Attr_{name}_QWK' for name in ATTRIBUTES]
    if any(key in result for key in keys):
        if not all(_finite(result.get(key)) for key in keys):
            result.pop(QWK_KEY, None)
            return result  # Never average a partial set of attributes.
        result[QWK_KEY] = math.fsum(float(result[key]) for key in keys) / len(keys)
    if _finite(result.get(QWK_KEY)) and _finite(result.get(SROCC_KEY)):
        result[SCORE_KEY] = float(result[QWK_KEY]) + float(result[SROCC_KEY])
    return result


def selection_score(metrics):
    """Return None when either required component is missing or non-finite."""
    return with_selection_metrics(metrics).get(SCORE_KEY)


def best_epoch(history):
    """Maximize the joint score; equal scores retain the earlier history entry."""
    winner = None
    for metrics in history:
        candidate = with_selection_metrics(metrics)
        score = candidate.get(SCORE_KEY)
        if score is not None and (winner is None or score > winner[SCORE_KEY]):
            winner = candidate
    return winner
