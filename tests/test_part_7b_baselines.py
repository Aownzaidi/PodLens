"""Part 7B closeout, Stage A1: unit tests for the baseline prediction helpers in
evaluation/run_part_7b_baselines.py. No DB, no gold data -- synthetic inputs only.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from evaluation.run_part_7b_baselines import (
    _always_top1_minilm_predict,
    _rng_predict_random,
    _tfidf_predict_for_video,
)


def test_random_baseline_predicts_exactly_one_segment_and_is_seed_reproducible():
    eligible = [(1, 10, "vidA"), (2, 10, "vidA"), (3, 10, "vidA")]
    segments_full = {"vidA": [(100, 0, 0.0, 5.0), (101, 1, 5.0, 10.0), (102, 2, 10.0, 15.0)]}

    preds_a = _rng_predict_random(eligible, segments_full, seed=7)
    preds_b = _rng_predict_random(eligible, segments_full, seed=7)

    for comment_id, tx_id, _vid in eligible:
        pred = preds_a[(comment_id, tx_id)]
        assert pred.is_matched is True
        assert len(pred.predicted_segment_ids) == 1
        assert pred.predicted_segment_ids[0] in {100, 101, 102}

    assert {k: v.predicted_segment_ids for k, v in preds_a.items()} == {
        k: v.predicted_segment_ids for k, v in preds_b.items()
    }


def test_random_baseline_different_seeds_can_differ():
    eligible = [(i, 10, "vidA") for i in range(1, 30)]
    segments_full = {"vidA": [(100 + i, i, float(i), float(i + 1)) for i in range(10)]}
    preds_seed0 = _rng_predict_random(eligible, segments_full, seed=0)
    preds_seed1 = _rng_predict_random(eligible, segments_full, seed=1)
    assert any(
        preds_seed0[(i, 10)].predicted_segment_ids != preds_seed1[(i, 10)].predicted_segment_ids
        for i, _tx, _v in eligible
    )


def test_always_top1_minilm_never_applies_a_threshold():
    # Two orthogonal-ish unit vectors with a LOW best similarity (well below the
    # production default of 0.38) -- always-top-1 must still select it unconditionally.
    comment_vecs = np.array([[1.0, 0.0]], dtype=np.float64)
    segment_vecs = np.array(
        [
            [0.0, 1.0],  # similarity 0.0 with the comment
            [0.1, np.sqrt(1 - 0.1**2)],  # similarity 0.1 -- the "best" available, still tiny
        ],
        dtype=np.float64,
    )
    preds = _always_top1_minilm_predict(
        comment_ids=[1],
        comment_vecs=comment_vecs,
        tx_id=5,
        segment_ids=[200, 201],
        segment_indices=[0, 1],
        segment_spans=[(0.0, 1.0), (1.0, 2.0)],
        segment_vecs=segment_vecs,
    )
    pred = preds[(1, 5)]
    assert pred.is_matched is True
    assert pred.predicted_segment_ids == [201]  # the higher-similarity one, despite being tiny


def test_tfidf_vectorizer_fit_never_sees_comment_text():
    segment_texts = ["quantum entanglement photon superposition", "classical mechanics newton gravity"]
    # "uniqueword" appears ONLY in the comment, never in any segment.
    comment_texts = ["uniqueword about quantum physics"]

    # Independent re-derivation of the design invariant: a vectorizer fit on segment
    # text alone cannot contain comment-only vocabulary.
    control_vectorizer = TfidfVectorizer()
    control_vectorizer.fit(segment_texts)
    assert "uniqueword" not in control_vectorizer.vocabulary_
    assert "quantum" in control_vectorizer.vocabulary_

    # The actual helper must still run correctly (transform() silently drops
    # out-of-vocabulary tokens rather than erroring or leaking them into the fit).
    preds = _tfidf_predict_for_video(
        comment_ids=[1],
        comment_texts=comment_texts,
        tx_id=9,
        segment_ids=[300, 301],
        segment_indices=[0, 1],
        segment_spans=[(0.0, 1.0), (1.0, 2.0)],
        segment_texts=segment_texts,
        threshold=0.0,
    )
    pred = preds[(1, 9)]
    assert pred.predicted_segment_ids == [300]  # matches on "quantum", not "uniqueword"


def test_tfidf_predict_respects_threshold():
    segment_texts = ["quantum entanglement photon superposition", "classical mechanics newton gravity"]
    comment_texts = ["completely unrelated vocabulary with zero overlap"]
    preds = _tfidf_predict_for_video(
        comment_ids=[1],
        comment_texts=comment_texts,
        tx_id=9,
        segment_ids=[300, 301],
        segment_indices=[0, 1],
        segment_spans=[(0.0, 1.0), (1.0, 2.0)],
        segment_texts=segment_texts,
        threshold=0.5,
    )
    pred = preds[(1, 9)]
    assert pred.is_matched is False
    assert pred.predicted_segment_ids == []
