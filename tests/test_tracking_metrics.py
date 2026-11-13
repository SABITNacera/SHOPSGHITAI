"""Tests des metriques MOT pures (CLEAR-MOT + IDF1)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from shopsight.tracking_metrics import (
    MotBox,
    evaluate_mot,
    iou_xyxy,
    load_mot_file,
    load_tracks_parquet,
)

UNIT = (0.0, 0.0, 10.0, 10.0)


def _box(frame_idx: int, track_id: int, bbox: tuple[float, float, float, float] = UNIT) -> MotBox:
    return MotBox(frame_idx=frame_idx, track_id=track_id, bbox=bbox)


def test_iou_xyxy_perfect_partial_and_disjoint() -> None:
    assert iou_xyxy(UNIT, UNIT) == pytest.approx(1.0)
    assert iou_xyxy(UNIT, (0.0, 0.0, 5.0, 10.0)) == pytest.approx(0.5)
    assert iou_xyxy(UNIT, (20.0, 20.0, 30.0, 30.0)) == 0.0


def test_perfect_tracking_has_unit_scores() -> None:
    ground_truth = [_box(frame, 1) for frame in range(3)]
    predictions = [_box(frame, 1) for frame in range(3)]

    metrics = evaluate_mot(ground_truth, predictions)

    assert metrics.n_matches == 3
    assert metrics.n_misses == 0
    assert metrics.n_false_positives == 0
    assert metrics.n_id_switches == 0
    assert metrics.n_fragmentations == 0
    assert metrics.mota == pytest.approx(1.0)
    assert metrics.motp == pytest.approx(1.0)
    assert metrics.idf1 == pytest.approx(1.0)
    assert metrics.idp == pytest.approx(1.0)
    assert metrics.idr == pytest.approx(1.0)
    assert metrics.idsw_rate == pytest.approx(0.0)
    assert metrics.idtp == 3
    assert metrics.idfp == 0
    assert metrics.idfn == 0


def test_one_id_switch_is_counted_in_mota_and_idf1() -> None:
    ground_truth = [_box(0, 7), _box(1, 7)]
    predictions = [_box(0, 1), _box(1, 2)]

    metrics = evaluate_mot(ground_truth, predictions)

    assert metrics.n_id_switches == 1
    assert metrics.mota == pytest.approx(0.5)
    assert metrics.idf1 == pytest.approx(0.5)
    assert metrics.idsw_rate == pytest.approx(1.0)
    assert (metrics.idtp, metrics.idfp, metrics.idfn) == (1, 1, 1)


def test_one_miss_reduces_recall_and_keeps_precision() -> None:
    ground_truth = [_box(0, 1), _box(1, 1)]
    predictions = [_box(0, 1)]

    metrics = evaluate_mot(ground_truth, predictions)

    assert metrics.n_misses == 1
    assert metrics.n_false_positives == 0
    assert metrics.mota == pytest.approx(0.5)
    assert metrics.idf1 == pytest.approx(2.0 / 3.0)
    assert metrics.idp == pytest.approx(1.0)
    assert metrics.idr == pytest.approx(0.5)


def test_one_false_positive_reduces_precision() -> None:
    ground_truth = [_box(0, 1)]
    predictions = [_box(0, 1), _box(0, 2, (100.0, 100.0, 110.0, 110.0))]

    metrics = evaluate_mot(ground_truth, predictions)

    assert metrics.n_false_positives == 1
    assert metrics.mota == pytest.approx(0.0)
    assert metrics.idf1 == pytest.approx(2.0 / 3.0)
    assert metrics.idfp == 1


def test_box_below_iou_threshold_is_miss_and_false_positive() -> None:
    ground_truth = [_box(0, 1)]
    predictions = [_box(0, 1, (8.0, 0.0, 18.0, 10.0))]  # IoU = 0,2

    metrics = evaluate_mot(ground_truth, predictions, iou_threshold=0.5)

    assert metrics.n_matches == 0
    assert metrics.n_misses == 1
    assert metrics.n_false_positives == 1
    assert metrics.mota == pytest.approx(-1.0)
    assert metrics.motp is None
    assert metrics.idf1 == pytest.approx(0.0)


def test_fragmentation_counts_track_interruptions_not_end_of_clip() -> None:
    ground_truth = [_box(frame, 1) for frame in range(4)]
    predictions = [_box(0, 1), _box(1, 1), _box(3, 1)]

    metrics = evaluate_mot(ground_truth, predictions)

    assert metrics.n_fragmentations == 1
    assert metrics.n_misses == 1
    assert metrics.n_matches == 3


def test_track_ending_is_not_a_fragmentation() -> None:
    ground_truth = [_box(frame, 1) for frame in range(2)]
    predictions = [_box(0, 1)]

    metrics = evaluate_mot(ground_truth, predictions)

    assert metrics.n_fragmentations == 0


def test_duplicate_detection_in_same_frame_is_rejected() -> None:
    ground_truth = [_box(0, 1), _box(0, 1)]

    with pytest.raises(ValueError, match="plusieurs boites"):
        evaluate_mot(ground_truth, [])


def test_empty_inputs_have_undefined_scores() -> None:
    metrics = evaluate_mot([], [])

    assert metrics.n_gt_detections == 0
    assert metrics.n_pred_detections == 0
    assert metrics.mota is None
    assert metrics.motp is None
    assert metrics.idf1 is None
    assert metrics.idsw_rate is None


def test_hota_is_explicitly_pending() -> None:
    metrics = evaluate_mot([_box(0, 1)], [_box(0, 1)])

    payload = metrics.to_dict()

    assert payload["metrics"]["HOTA"] is None
    assert payload["hota"]["status"] == "PENDING"
    assert "non implemente" in payload["hota"]["reason"]


def test_load_mot_file_converts_boxes_and_skips_ignore_rows(tmp_path: Path) -> None:
    path = tmp_path / "gt.txt"
    path.write_text(
        "# frame,id,left,top,width,height,conf,class,visibility\n"
        "1,5,10,20,30,40,1,0,1\n"
        "2 5 10 20 30 40 1 0 1\n"
        "3,6,0,0,10,10,0,0,0\n"
        "4,-1,0,0,10,10,1,0,1\n",
        encoding="utf-8",
    )

    boxes = load_mot_file(path, is_ground_truth=True, frame_offset=1)

    assert [(box.frame_idx, box.track_id) for box in boxes] == [(0, 5), (1, 5)]
    assert boxes[0].xyxy == pytest.approx((10.0, 20.0, 40.0, 60.0))


def test_load_mot_file_filters_predictions_by_confidence(tmp_path: Path) -> None:
    path = tmp_path / "pred.txt"
    path.write_text(
        "1,1,0,0,10,10,0.20\n"
        "1,2,0,0,10,10,0.80\n",
        encoding="utf-8",
    )

    boxes = load_mot_file(path, min_confidence=0.5, frame_offset=0)

    assert [box.track_id for box in boxes] == [2]


def test_load_tracks_parquet_filters_confidence(tmp_path: Path) -> None:
    path = tmp_path / "tracks.parquet"
    pd.DataFrame(
        {
            "frame_idx": [0, 0],
            "track_id": [1, 2],
            "x1": [0.0, 50.0],
            "y1": [0.0, 50.0],
            "x2": [10.0, 60.0],
            "y2": [10.0, 60.0],
            "conf": [0.2, 0.9],
        }
    ).to_parquet(path, index=False)

    boxes = load_tracks_parquet(path, min_confidence=0.5)

    assert [box.track_id for box in boxes] == [2]
    assert boxes[0].bbox == pytest.approx((50.0, 50.0, 60.0, 60.0))


def test_negative_frame_is_rejected() -> None:
    with pytest.raises(ValueError, match="frame negative"):
        MotBox(frame_idx=-1, track_id=1, bbox=UNIT)
