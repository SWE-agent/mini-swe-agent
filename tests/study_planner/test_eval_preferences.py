import json
import shutil

import pytest

from study_planner.eval import calculate_metrics, evaluate_cases


@pytest.mark.parametrize(
    ("case", "blocks", "respected"),
    [
        ("morning_preference", [("26T08:00", "26T10:00")], True),
        ("evening_preference", [("26T08:00", "26T10:00")], False),
        ("minimum_breaks", [("26T14:00", "26T15:00", "cs_hw"), ("26T15:30", "26T16:30", "math_hw")], True),
        ("high_vs_low_priority", [("26T14:00", "26T16:00", "bio_quiz"), ("27T14:00", "27T16:00", "cs_project")], False),
        ("simple_week", [("26T14:00", "26T16:00")], None),
    ],
)
def test_preference_evaluation(tmp_path, case, blocks, respected):
    shutil.copy(f"eval_cases/{case}.json", tmp_path)
    task_id = json.loads((tmp_path / f"{case}.json").read_text())["tasks"][0]["id"]
    schedule = json.dumps(
        {
            "blocks": [
                {"task_id": (b[2:] or [task_id])[0], "start": f"2026-10-{b[0]}", "end": f"2026-10-{b[1]}"}
                for b in blocks
            ]
        }
    )
    [result] = evaluate_cases(lambda _: schedule, tmp_path)
    assert result["schedule_valid"] and result["preferences_respected"] is respected
    assert calculate_metrics([result])["preference_adherence_rate"] == (None if respected is None else float(respected))
