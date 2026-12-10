from unittest import TestCase

from .search_questions import make_search_cards


class SearchQuestionTests(TestCase):
    chunk = (
        "Introduction to Information Retrieval Sec. 4.4 "
        "Index construction ▪Term-partitioned: one machine handles a subrange of terms "
        "▪Document-partitioned: one machine handles a subrange of documents "
        "▪BSBI: Blocked Sort-Based Indexing"
    )

    def test_compares_both_facts_from_flattened_chunks(self):
        query = "What is the difference between term partitioning and document partitioning?"
        card = make_search_cards(query, [self.chunk])[0]
        self.assertEqual(card["text"], self.chunk)
        self.assertIn("subrange of terms", card["draft"]["answer"])
        self.assertIn("subrange of documents", card["draft"]["answer"])
        self.assertNotIn("BSBI", card["draft"]["answer"])

    def test_new_query_changes_question_and_duplicate_is_hidden(self):
        first, second = make_search_cards("What does BSBI stand for?", [self.chunk, self.chunk])
        self.assertEqual(first["draft"]["answer"], "Blocked Sort-Based Indexing.")
        self.assertIsNone(second["draft"])

    def test_unrelated_query_has_no_draft(self):
        self.assertIsNone(make_search_cards("How does convolution work?", [self.chunk])[0]["draft"])

    def test_incomplete_comparison_has_no_draft(self):
        source = "▪Term-partitioned: one machine handles a subrange of terms"
        self.assertIsNone(make_search_cards("Compare term and document partitioning", [source])[0]["draft"])
