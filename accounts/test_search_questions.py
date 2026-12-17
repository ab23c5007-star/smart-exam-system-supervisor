from unittest import TestCase

from .search_questions import find_search_answer


class SearchQuestionTests(TestCase):
    chunk = (
        "Introduction to Information Retrieval Sec. 4.4 "
        "Index construction ▪Term-partitioned: one machine handles a subrange of terms "
        "▪Document-partitioned: one machine handles a subrange of documents "
        "▪BSBI: Blocked Sort-Based Indexing"
    )

    def test_compares_both_facts_from_flattened_chunks(self):
        query = "What is the difference between term partitioning and document partitioning?"
        card = find_search_answer(query, [self.chunk])
        self.assertEqual(card["text"], self.chunk)
        self.assertIn("subrange of terms", card["draft"]["answer"])
        self.assertIn("subrange of documents", card["draft"]["answer"])
        self.assertNotIn("BSBI", card["draft"]["answer"])

    def test_acronym_answer_is_one_hit_even_if_retrieval_matches_multiple_chunks(self):
        result = find_search_answer("What does BSBI stand for?", ["SPIMI: Single-pass in-memory indexing.", self.chunk, self.chunk])
        self.assertEqual(result["text"], self.chunk)
        self.assertEqual(result["draft"]["answer"], "Blocked Sort-Based Indexing.")
        self.assertEqual(result["draft"]["question"], "What does BSBI stand for?")

    def test_simple_definition_returns_the_expansion(self):
        self.assertEqual(
            find_search_answer("What is BSBI?", [self.chunk])["draft"]["answer"],
            "Blocked Sort-Based Indexing.",
        )

    def test_unrelated_query_has_no_answer(self):
        self.assertIsNone(find_search_answer("How does convolution work?", [self.chunk]))

    def test_matching_acronym_does_not_answer_a_different_relationship(self):
        for query in ("How does BSBI work?", "What does BSBI do?", "When was BSBI introduced?", "Does BSBI require sorting?"):
            with self.subTest(query=query):
                self.assertIsNone(find_search_answer(query, [self.chunk]))

    def test_incomplete_comparison_has_no_answer(self):
        source = "?Term-partitioned: one machine handles a subrange of terms"
        self.assertIsNone(find_search_answer("Compare term and document partitioning", [source]))

    def test_conflicting_top_expansions_have_no_single_answer(self):
        self.assertIsNone(find_search_answer(
            "What does IR stand for?", ["IR: Information Retrieval.", "IR: Image Recognition."]
        ))

    def test_expansion_stops_before_slide_subtitle_in_flattened_excerpt(self):
        chunk = (
            "Introduction to Information Retrieval Sec. 4.2 BSBI: Blocked sort-based Indexing "
            "(Sorting with fewer disk seeks) \u25aa8-byte records (termID, docID)"
        )
        result = find_search_answer("What is BSBI?", [chunk])
        self.assertEqual(result["draft"]["answer"], "Blocked sort-based Indexing.")
        self.assertEqual(result["text"], chunk)
