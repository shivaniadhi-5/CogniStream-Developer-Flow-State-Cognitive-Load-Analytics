import unittest
from unittest import result

import pandas as pd

from utils_data import (
    calculate_score,
    generate_demo_data,
    prepare_data,
    summarize,
)


class CogniStreamTests(unittest.TestCase):
    def test_demo_is_reproducible(self):
        first = generate_demo_data(seed=42)
        second = generate_demo_data(seed=42)
        pd.testing.assert_frame_equal(first, second)

    def test_score_example(self):
        sample = pd.DataFrame(
            {
                "duration_minutes": [60],
                "focus_minutes": [45],
                "interruptions": [2],
                "context_switches": [4],
            }
        )

        self.assertAlmostEqual(
            float(calculate_score(sample).iloc[0]),
            62.5,
        )

    def test_invalid_rows_and_duplicates_are_removed(self):
        row = {
            "start_time": "2026-10-12T09:00:00Z",
            "developer_id": "DEV-001",
            "team": "Atlas",
            "task_type": "Testing",
            "duration_minutes": 60,
            "focus_minutes": 45,
            "interruptions": 2,
            "context_switches": 4,
        }

        invalid = dict(row)
        invalid["focus_minutes"] = 90

        cleaned, quality = prepare_data(
            pd.DataFrame([row, row, invalid])
        )

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(quality["invalid_rows"], 1)
        self.assertEqual(quality["duplicate_rows"], 1)

    def test_missing_columns_raise_error(self):
        with self.assertRaises(ValueError):
            prepare_data(pd.DataFrame({"team": ["Atlas"]}))

    def test_small_groups_are_suppressed(self):
        raw = generate_demo_data()
        cleaned, _ = prepare_data(raw)

        one_developer = cleaned[
            cleaned["developer_id"] == cleaned["developer_id"].iloc[0]
        ]

        result = summarize(one_developer, ["team"])
        self.assertTrue(result.empty)

    def test_summary_returns_dataframe(self):
        raw = generate_demo_data(seed=42)
        cleaned, _ = prepare_data(raw)

        result = summarize(cleaned, ["team"])

        self.assertIsInstance(result, pd.DataFrame)
        
if __name__ == "__main__":
    def test_summary_handles_empty_dataframe(self):
        empty_data = pd.DataFrame(
            columns=[
                "start_time",
                "developer_id",
                "team",
                "task_type",
                "duration_minutes",
                "focus_minutes",
                "interruptions",
                "context_switches",
            ]
        )

        result = summarize(empty_data, ["team"])

        self.assertIsInstance(result, pd.DataFrame)
        self.assertTrue(result.empty)    
    unittest.main()
