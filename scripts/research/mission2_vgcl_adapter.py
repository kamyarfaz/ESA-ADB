"""Non-fitting timing/evaluation adapter for the pinned external VGCL study.

This module cannot train or score a model. It makes the source recipe's index,
feedback and evaluation contracts testable before a reproduction is launched.
See docs/research/mission2-vgcl-reproduction-protocol-2026-12-21.md.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

from esa_thesis.evaluation.esa import EventEvaluator, timestamps_ns


@dataclass(frozen=True)
class Recipe:
    window: int = 250
    horizon: int = 10
    batch: int = 70
    batches_per_experience: int = 7680
    grid_seconds: int = 18
    threshold_stride: int = 70
    alarm_buffer: int = 200

    def __post_init__(self):
        for name in ('window', 'horizon', 'batch', 'batches_per_experience',
                     'grid_seconds', 'threshold_stride'):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if (not isinstance(self.alarm_buffer, int) or isinstance(self.alarm_buffer, bool)
                or self.alarm_buffer < 0 or self.alarm_buffer % 2):
            raise ValueError('This adapter requires an even nonnegative alarm buffer')


def stream_plan(rows, recipe=Recipe()):
    """Batch metadata; the forward call uses inputs, not future targets.

    Author Dataset nevertheless materializes all horizon targets. Record both
    that last target and the first target actually used for residual scoring.
    The source saves only the first input row of each sliding window to replay.
    """
    if not isinstance(rows, int) or isinstance(rows, bool) or rows < 0:
        raise ValueError('rows must be a nonnegative integer')
    windows = max(0, rows - recipe.window - recipe.horizon + 1)
    records = []
    for batch_idx, start in enumerate(range(0, windows, recipe.batch)):
        last = min(start + recipe.batch, windows) - 1
        records.append(dict(
            batch=batch_idx, replay_first=start, replay_last=last,
            input_last=last + recipe.window - 1,
            first_target_first=start + recipe.window,
            first_target_last=last + recipe.window,
            materialized_target_last=last + recipe.window + recipe.horizon - 1,
            update_after_batch=(batch_idx + 1) % recipe.batches_per_experience == 0))
    return records


def alarm_ready_indices(score_rows, recipe=Recipe()):
    """Conservative DATA-availability bounds for the default rolling detector.

    Index zero is the first forecast residual, not the first input row. Covers
    warm-up replacement, whole-block thresholds and symmetric alarm dilation.
    It excludes compute time and is not an operational-latency measurement.
    The original detector raises IndexError for <= 2*window residuals.
    """
    if not isinstance(score_rows, int) or score_rows <= 2 * recipe.window:
        raise ValueError('Author rolling detector requires > 2*window scores')
    index = np.arange(score_rows, dtype=np.int64)
    block_end = np.minimum((index // recipe.threshold_stride + 1)
                           * recipe.threshold_stride - 1, score_rows - 1)
    block_end[:2 * recipe.window] = block_end[2 * recipe.window]
    # Initial smoothed errors use up to score 2*window-1. The overwritten
    # thresholds depend on at least score 2*window, so block_end covers both.
    rightmost = np.minimum(index + recipe.alarm_buffer // 2, score_rows - 1)
    return block_end[rightmost]


def require_feedback_available(row_times, available_times, decision_time):
    """Refuse replay if any supplied label (including nominal) is not known.

    Caller must provide real receipt times, or explicitly declare oracle
    availability for an author-compatible retrospective reproduction.
    """
    rows = pd.DatetimeIndex(pd.to_datetime(row_times, utc=True))
    available = pd.DatetimeIndex(pd.to_datetime(available_times, utc=True))
    decision = pd.Timestamp(decision_time)
    if decision.tzinfo is None:
        decision = decision.tz_localize('UTC')
    else:
        decision = decision.tz_convert('UTC')
    if len(rows) == 0 or len(rows) != len(available):
        raise ValueError('Nonempty aligned row and feedback times required')
    if rows.hasnans or available.hasnans or pd.isna(decision):
        raise ValueError('Missing feedback times are not permission to replay')
    if (available < rows).any() or (rows > decision).any() or (available > decision).any():
        raise ValueError('Replay would use unobserved data or unavailable feedback')
    return True


def pad_author_predictions(prediction, rows, recipe=Recipe()):
    values = np.asarray(prediction)
    expected = rows - recipe.window - recipe.horizon + 1
    if values.ndim != 2 or values.shape[0] != expected or values.shape[1] == 0:
        raise ValueError('Prediction shape does not match window/target alignment')
    if not np.isin(values, [0, 1]).all():
        raise ValueError('Binary predictions required; no score fitting here')
    # Preserve the source's prefix/suffix zero convention, but retain coverage
    # independently so padding cannot be mistaken for evaluated observations.
    padded = np.zeros((rows, values.shape[1]), dtype=np.uint8)
    covered = np.zeros(rows, dtype=bool)
    stop = recipe.window + len(values)
    padded[recipe.window:stop] = values
    covered[recipe.window:stop] = True
    return padded, covered


def corrected_views(times, channel_predictions, annotations, channels):
    """Four corrected metric/ID views; whole-system labels remain unfiltered.

    Does not apply the author's MinMaxScaler to already-binary predictions.
    All-positive channel predictions must remain positive. No model selection.
    """
    times = timestamps_ns(times)
    pred = np.asarray(channel_predictions)
    if (not channels or len(set(channels)) != len(channels) or pred.ndim != 2
            or pred.shape != (len(times), len(channels)) or not np.isin(pred, [0, 1]).all()):
        raise ValueError('Unique channels and aligned binary predictions required')
    if 'Channel' not in annotations:
        raise ValueError('Channel metadata required to distinguish evaluation scopes')
    pooled = pred.max(axis=1).astype(np.uint8)
    result = []
    for scope in ('whole_system', 'input_panel'):
        labels = (annotations if scope == 'whole_system'
                  else annotations[annotations.Channel.isin(channels)])
        for definition, categories in (('anomaly_only', ('Anomaly',)),
                                       ('all_events', ('Anomaly', 'Rare Event'))):
            evaluator = EventEvaluator(times, labels, categories)
            starts, ends, closed = evaluator.prediction_intervals(pooled)
            detected = sorted(aid for aid, intervals in evaluator.by_id.items()
                              if any(evaluator._overlaps(starts, ends, closed, lo, hi).any()
                                     for lo, hi in intervals))
            missed = sorted(set(evaluator.by_id) - set(detected))
            result.append(dict(scope=scope, definition=definition,
                               metrics=evaluator.score(pooled), detected_ids=detected,
                               missed_ids=missed))
    return result
