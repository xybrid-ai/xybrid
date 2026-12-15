"""Reference comparison keeps preparation disagreements separate from drift."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_reference as comparison
from hf_reference import digest


class Comparison(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.hf = self.root / "hf"
        self.native = self.root / "native"
        self.hf.mkdir()
        self.native.mkdir()
        self.hf_case = {
            "id": "sample", "split": "held_out", "status": "complete", "request_sha256": "request",
            "passes": [{"question": "q", "prompt": "same", "token_ids": [1],
                        "selected": {"groups": [[2], [3]], "raw_scores": ["0x3f800000", "0x00000000"], "log_probabilities": ["0xbf000000", "0xbfc00000"]},
                        "result": {"answers": {"q": {"type": "choice", "choice": "a", "probabilities": {"a": 0.6, "b": 0.4}}}}}],
        }
        self.native_case = {
            "request_sha256": "request", "upstream": {
                "prepare": {"passes": [{"questions": ["q"], "texts": ["same"], "token_ids": [1], "token_groups": [1],
                                        "select": [2, 3]}],
                            "answers": [{"question": "q", "pass": 0, "output_index": 0}]},
                "evaluate": {"raw_scores": [["0x40000000", "0x00000000"]]},
                "finalize": {"answers": {"q": {"type": "choice", "choice": "b", "probabilities": {"a": 0.4, "b": 0.6}}}},
            },
        }

    def tearDown(self):
        self.temporary.cleanup()

    def stage(self):
        hf_file = self.hf / "sample.json"
        hf_file.write_text(json.dumps(self.hf_case))
        (self.native / "sample.observation.json").write_text(json.dumps(self.native_case))
        (self.hf / "collection.json").write_text(json.dumps({
            "counts": {"selected": 1, "executed": 1},
            "settings": {"set_size": 1, "batch_rows": 1},
            "cases": [{"id": "sample", "sha256": digest(hf_file)}],
        }))
        (self.native / "collection.json").write_text(json.dumps({
            "status": "complete", "collector": {"official": True}, "corpus": {"selected": 1},
            "artifact": {"id": "fixture"},
            "cases": [{"id": "sample", "status": "observed", "observation": "sample.observation.json"}],
        }))

    def test_matching_preparation_records_errors_and_changed_answers_without_promoting(self):
        self.stage()
        report = comparison.compare(self.hf, self.native, 1)
        self.assertFalse(report["promotion_qualified"])
        self.assertEqual(report["matching_preparation_maxima"]["absolute_selected_logit"], 1.0)
        self.assertAlmostEqual(report["matching_preparation_maxima"]["absolute_probability"], 0.2)
        self.assertEqual(report["counts"]["changed_selected_answers"], 1)

    def test_prompt_difference_cannot_be_absorbed_into_numeric_error(self):
        self.hf_case["passes"][0]["prompt"] = "different semantics"
        self.stage()
        report = comparison.compare(self.hf, self.native, 1)
        self.assertEqual(report["counts"]["preparation_differences"], 1)
        self.assertNotIn("max_observed_abs_logit", report["cases"][0]["questions"][0])
        self.assertEqual(report["counts"]["changed_selected_answers"], 1)

    def test_packed_upstream_questions_compare_answers_but_not_preparation_or_logits(self):
        second = json.loads(json.dumps(self.hf_case["passes"][0]))
        second["question"] = "r"
        second["result"] = {"answers": {"r": {"type": "choice", "choice": "a", "probabilities": {"a": 0.6, "b": 0.4}}}}
        self.hf_case["passes"].append(second)
        upstream = self.native_case["upstream"]
        upstream["prepare"] = {
            "passes": [{"questions": ["q", "r"], "texts": ["same", "QUESTION:\nmore"], "token_ids": [1, 4],
                        "token_groups": [1, 2], "select": [2, 3, 2, 3]}],
            "answers": [{"question": "q", "pass": 0, "output_index": 0}, {"question": "r", "pass": 0, "output_index": 1}],
        }
        upstream["evaluate"] = {"raw_scores": [["0x40000000", "0x00000000", "0x3f800000", "0x00000000"]]}
        upstream["finalize"]["answers"]["r"] = {"type": "choice", "choice": "a", "probabilities": {"a": 0.6, "b": 0.4}}
        self.stage()
        report = comparison.compare(self.hf, self.native, 1)
        self.assertEqual(report["counts"]["packed_preparations"], 1)
        self.assertEqual(report["counts"]["preparation_differences"], 0)
        self.assertEqual(report["counts"]["changed_selected_answers"], 1)
        questions = report["cases"][0]["questions"]
        self.assertTrue(all(q["packed_upstream"] and "max_observed_abs_logit" not in q for q in questions))
        self.assertEqual(report["matching_preparation_maxima"]["absolute_selected_logit"], 0.0)

    def test_packed_yes_no_answers_record_their_noul_difference(self):
        second = json.loads(json.dumps(self.hf_case["passes"][0]))
        second["question"] = "r"
        second["result"] = {"answers": {"r": {"type": "noul", "noul": 0.1}}}
        self.hf_case["passes"].append(second)
        upstream = self.native_case["upstream"]
        upstream["prepare"] = {
            "passes": [{"questions": ["q", "r"], "texts": ["same", "QUESTION:\nmore"], "token_ids": [1, 4],
                        "token_groups": [1, 2], "select": [2, 3, 4, 5]}],
            "answers": [{"question": "q", "pass": 0, "output_index": 0}, {"question": "r", "pass": 0, "output_index": 1}],
        }
        upstream["evaluate"] = {"raw_scores": [["0x40000000", "0x00000000", "0x3f800000", "0x00000000"]]}
        upstream["finalize"]["answers"]["r"] = {"type": "noul", "noul": 0.9}
        self.stage()
        report = comparison.compare(self.hf, self.native, 1)
        noul = report["cases"][0]["questions"][1]
        self.assertTrue(noul["packed_upstream"])
        self.assertNotIn("same_selected_answer", noul)
        self.assertAlmostEqual(noul["abs_noul_difference"], 0.8)
        self.assertAlmostEqual(report["answer_only_maxima"]["absolute_noul"], 0.8)
        self.assertEqual(report["matching_preparation_maxima"]["absolute_probability"], 0.0)

    def test_unmatched_preparation_records_a_yes_no_difference_outside_the_maxima(self):
        self.hf_case["passes"][0]["prompt"] = "different semantics"
        self.hf_case["passes"][0]["result"] = {"answers": {"q": {"type": "noul", "noul": 0.25}}}
        self.native_case["upstream"]["finalize"]["answers"]["q"] = {"type": "noul", "noul": 0.75}
        self.stage()
        report = comparison.compare(self.hf, self.native, 1)
        self.assertEqual(report["counts"]["preparation_differences"], 1)
        self.assertEqual(report["cases"][0]["questions"][0]["abs_noul_difference"], 0.5)
        self.assertEqual(report["answer_only_maxima"]["absolute_noul"], 0.5)
        self.assertEqual(report["matching_preparation_maxima"]["absolute_probability"], 0.0)

    def test_matching_yes_no_preparation_stays_in_the_matching_maxima(self):
        self.hf_case["passes"][0]["result"] = {"answers": {"q": {"type": "noul", "noul": 0.25}}}
        self.native_case["upstream"]["finalize"]["answers"]["q"] = {"type": "noul", "noul": 0.75}
        self.stage()
        report = comparison.compare(self.hf, self.native, 1)
        self.assertNotIn("abs_noul_difference", report["cases"][0]["questions"][0])
        self.assertEqual(report["matching_preparation_maxima"]["absolute_probability"], 0.5)
        self.assertEqual(report["answer_only_maxima"]["absolute_noul"], 0.0)

    def test_question_order_must_match(self):
        self.hf_case["passes"][0]["question"] = "other"
        self.stage()
        with self.assertRaisesRegex(ValueError, "question order differs"):
            comparison.compare(self.hf, self.native, 1)

    def test_hf_refusals_are_explicit_case_results(self):
        self.hf_case.update(status="failed", error_type="ValueError", error="fixture refusal", passes=[])
        self.stage()
        report = comparison.compare(self.hf, self.native, 1)
        self.assertEqual(report["counts"]["hf_refused"], 1)
        self.assertEqual(report["counts"]["cases"], 1)

    def test_missing_expected_execution_cannot_pass(self):
        self.stage()
        with self.assertRaisesRegex(ValueError, "expected case count"):
            comparison.compare(self.hf, self.native, 2)

    def test_request_identity_must_match(self):
        self.native_case["request_sha256"] = "another request"
        self.stage()
        with self.assertRaisesRegex(ValueError, "requests differ"):
            comparison.compare(self.hf, self.native, 1)

    def test_normalized_readouts_cannot_be_mislabeled_raw_logits(self):
        del self.hf_case["passes"][0]["selected"]["log_probabilities"]
        self.stage()
        with self.assertRaisesRegex(ValueError, "separate raw-head"):
            comparison.compare(self.hf, self.native, 1)

    def test_partial_comparison_retains_full_source_receipt_counts(self):
        self.stage()
        receipt = json.loads((self.hf / "collection.json").read_text())
        receipt["counts"].update(selected=2, executed=2)
        receipt["cases"].append({"id": "unselected", "sha256": "not-read"})
        (self.hf / "collection.json").write_text(json.dumps(receipt))
        report = comparison.compare(self.hf, self.native, 1, {"sample"})
        self.assertEqual(report["source_case_counts"], {"hf": 2, "native": 1})
        self.assertEqual(report["selection"], ["sample"])
        self.assertEqual(report["counts"]["cases"], 1)
        with self.assertRaisesRegex(ValueError, "absent from a reference"):
            comparison.compare(self.hf, self.native, 1, {"unknown"})


if __name__ == "__main__":
    unittest.main()
