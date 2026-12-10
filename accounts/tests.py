from unittest import TestCase
from unittest.mock import patch

from . import question_generator as generator


class MCQBatchTests(TestCase):
    lecture = (
        "An inverted index maps terms to a posting list. "
        "Each posting list records documents that contain the term."
    )
    valid_item = (
        "Question 1:\nQuestion: What does an inverted index map terms to?\n"
        "A. A posting list\nB. A term frequency\n"
        "C. A page number\nD. A query prefix\n"
        "Correct Answer: A. A posting list"
    )

    def test_short_lecture_returns_accepted_item_and_shortfall(self):
        with patch.object(
            generator, "generate_one_mcq", return_value=self.valid_item
        ) as generate:
            result = generator.generate_question_from_text(self.lecture, count=3)

        self.assertIn(self.valid_item, result)
        self.assertIn("Generation incomplete: 1 of 3", result)
        self.assertEqual(generate.call_count, 1)

    def test_accepted_batch_does_not_include_shortfall(self):
        with patch.object(
            generator, "generate_one_mcq", return_value=self.valid_item
        ):
            result = generator.generate_question_from_text(self.lecture, count=1)

        self.assertEqual(result, self.valid_item)

    def test_shortfall_does_not_pad_with_duplicates_or_invalid_items(self):
        with (
            patch.object(generator, "split_lecture", return_value=["p1", "p2", "p3"]),
            patch.object(
                generator, "generate_one_mcq",
                side_effect=[self.valid_item, self.valid_item, "Generation failed: No valid choices."],
            ),
        ):
            result = generator.generate_multiple_mcqs(self.lecture, count=5)

        self.assertEqual(result.count(self.valid_item), 1)
        self.assertIn("Generation incomplete: 1 of 5", result)
        self.assertIn("Skipped duplicate question", result)

    def test_all_rejections_report_zero_accepted(self):
        with patch.object(
            generator, "generate_one_mcq", return_value="Generation failed: No valid choices."
        ):
            result = generator.generate_question_from_text(self.lecture, count=3)

        self.assertIn("Generation incomplete: 0 of 3", result)


class SourceBasedGenerationTests(TestCase):
    source = (
        "BSBI: Blocked sort-based indexing\n"
        "SPIMI:\nSingle-pass in-memory indexing\n"
        "Caching is defined as saving requested data for future use.\n"
        "Sharding is defined as dividing records across multiple machines.\n"
        "Replication is defined as keeping multiple copies of data.\n"
    )

    def test_full_source_batch_for_each_type_does_not_need_model(self):
        with patch.object(generator, "get_generator", side_effect=AssertionError("Model loaded")):
            for kind in ("mcq", "true_false", "essay"):
                with self.subTest(kind=kind):
                    result = generator.generate_question_from_text(
                        "a retrieved passage", kind, 3, source_text=self.source
                    )
                    self.assertNotIn("Generation incomplete", result)
                    marker = "Correct Answer:" if kind == "mcq" else (
                        "Answer:" if kind == "true_false" else "Model Answer:"
                    )
                    self.assertEqual(result.count(marker), 3)
        result = generator.generate_question_from_text("context", "true_false", 3, source_text=self.source)
        self.assertIn("Answer: True", result)
        self.assertIn("Answer: False", result)

    def test_each_mcq_has_four_distinct_options_and_one_marked_answer(self):
        import re
        result = generator.generate_question_from_text("context", "mcq", 3, source_text=self.source)
        for block in re.split(r"(?m)^MCQ \d+\n", result)[1:]:
            options = dict(re.findall(r"(?m)^([A-D])\. (.+)$", block))
            letter, answer = re.search(r"(?m)^Correct Answer: ([A-D])\. (.+)$", block).groups()
            self.assertEqual(len(set(options.values())), 4)
            self.assertEqual(options[letter], answer)
            self.assertEqual(list(options.values()).count(answer), 1)

    def test_model_timeout_preserves_accepted_short_answer(self):
        with patch.object(generator, "generate_ai_questions", side_effect=TimeoutError):
            result = generator.generate_question_from_text(
                "context", "essay", 3, source_text="BSBI: Blocked sort-based indexing"
            )
        self.assertIn("Model Answer: Blocked sort-based indexing.", result)
        self.assertIn("Generation incomplete: 1 of 3", result)
        self.assertIn("TimeoutError", result)

    def test_conflicting_and_truncated_facts_are_not_used(self):
        source = (
            "Caching is defined as saving data for later.\n"
            "Caching is defined as copying data after expiry.\n"
            "\u2022 Parser: Reads tokens from the input (including\n"
            "BSBI: Blocked sort-based indexing\n"
        )
        self.assertEqual(
            generator._exact_source_facts(source),
            [("BSBI", "Blocked sort-based indexing", True, False)],
        )

    def test_source_boundaries_are_used_only_for_fast_path(self):
        with patch.object(generator, "generate_ai_questions", return_value="Generation failed: unavailable") as gen:
            generator.generate_question_from_text(
                "retrieved context", "essay", 2, source_text="BSBI: Blocked sort-based indexing"
            )
        gen.assert_called_once_with("retrieved context", "essay", 1)


class ReviewQualityTests(TestCase):
    def test_mixed_batch_reserves_each_fact_once(self):
        from .question_quality import make_assessment_drafts

        source = (
            "BSBI: Blocked sort-based indexing\n"
            "SPIMI: Single-pass in-memory indexing\n"
            "Caching is defined as saving requested data for future use.\n"
            "Sharding is defined as dividing records across multiple machines."
        )
        result = make_assessment_drafts(source, {"mcq": 2, "true_false": 1, "essay": 1})
        self.assertEqual(result["mcq"].count("Correct Answer:"), 2)
        self.assertIn("What does BSBI stand for?", result["mcq"])
        self.assertNotIn("BSBI", result["true_false"] + result["essay"])
        self.assertNotIn("SPIMI", result["true_false"] + result["essay"])
        self.assertIn("defines Caching", result["true_false"])
        self.assertIn("define Sharding", result["essay"])

    def test_ranges_offer_only_ranges_and_no_unverified_fill(self):
        import re
        from .question_quality import make_assessment_drafts

        result = make_assessment_drafts("\u2022 Block sizes: 8KB to 256 KB.", {"mcq": 4})["mcq"]
        choices = re.findall(r"(?m)^[A-D]\. (.+)$", result)
        self.assertEqual(len(set(choices)), 4)
        self.assertTrue(all(re.fullmatch(r"\d+ KB to \d+ KB", x) for x in choices))
        self.assertIn("Generation incomplete: 1 of 4", result)

    def test_rejects_clipped_pdf_fragments(self):
        from .question_quality import make_assessment_drafts

        source = (
            "\u2022 Access to data in memory is much faster than access\n"
            "\u2022 But it is more efficient to do a multi-way merge, where you.\n"
            "\u2022 The master machine assigns each task to an idle machine."
        )
        result = make_assessment_drafts(source, {"true_false": 3})["true_false"]
        self.assertNotIn("faster than access", result)
        self.assertNotIn("where you", result)
        self.assertIn("assigns each task to an idle machine", result)
        self.assertIn("Generation incomplete: 1 of 3", result)
