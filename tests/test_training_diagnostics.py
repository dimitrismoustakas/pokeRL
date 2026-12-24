from collections import Counter
import json

import pytest
import torch

from scripts.train import (
    RunSummaryWriter,
    summarize_first_tera_turns,
    summarize_observation_history,
)


def test_summarize_observation_history_reports_causal_input_coverage() -> None:
    obs = {
        "recent_event_meta": torch.tensor(
            [[[1.0, 0.0, 0.0], [1.0, 1.0, 0.25]], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]
        ),
        "recent_event_mask": torch.tensor(
            [
                [[False, False, True], [False, True, True]],
                [[True, True, True], [False, False, False]],
            ]
        ),
        "prev_own_valid": torch.tensor(
            [[[True, True], [True, False]], [[False, False], [True, True]]]
        ),
    }

    metrics = summarize_observation_history(obs)

    assert metrics["history_event_segment_coverage"] == pytest.approx(0.75)
    assert metrics["history_partial_segment_fraction"] == pytest.approx(1 / 3)
    assert metrics["history_overflow_segment_fraction"] == pytest.approx(1 / 3)
    assert metrics["history_events_per_valid_segment"] == pytest.approx(2.0)
    assert metrics["history_previous_intent_slot_coverage"] == pytest.approx(0.625)


def test_summarize_first_tera_turns_keeps_nonuse_in_denominator() -> None:
    summary = summarize_first_tera_turns(Counter([1, 3, 3]), completed_battles=5)

    assert summary["tera_used_fraction"] == pytest.approx(0.6)
    assert summary["turn_one_fraction"] == pytest.approx(0.2)
    assert summary["avg_first_tera_turn"] == pytest.approx(7 / 3)
    assert summary["first_tera_turn_distribution"] == [
        {"turn": 1, "count": 1},
        {"turn": 3, "count": 2},
    ]


def test_live_summary_keeps_updates_once_when_status_changes(tmp_path):
    path = tmp_path / "training.json"
    writer = RunSummaryWriter(str(path))
    summary = {"status": "running", "updates": []}
    writer.write(summary)
    assert json.loads(path.read_bytes()) == summary
    for update in (4051, 4052):
        summary["updates"].append({"update": update, "completed_battles": 1000})
        summary["global_step"] = update * 9216
        writer.write(summary)
        assert json.loads(path.read_bytes()) == summary
    summary["status"] = "completed"
    writer.write(summary)
    assert json.loads(path.read_bytes()) == summary
