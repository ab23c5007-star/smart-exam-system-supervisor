import re
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.test import Client, TestCase
from django.urls import reverse

from .models import CourseMaterial, Profile, SavedQuestionDraft


class SavedQuestionDraftTests(TestCase):
    CHUNK = "BSBI: Blocked sort-based indexing."

    @classmethod
    def setUpTestData(cls):
        user_model = get_user_model()
        cls.teacher = user_model.objects.create_user(username="owner")
        cls.other = user_model.objects.create_user(username="other")
        cls.student = user_model.objects.create_user(username="student")
        for user, role in ((cls.teacher, "teacher"), (cls.other, "teacher"), (cls.student, "student")):
            Profile.objects.create(user=user, role=role)
        cls.lecture = CourseMaterial.objects.create(
            teacher=cls.teacher, title="IR", file="course_materials/IR.pdf"
        )
        cls.second_lecture = CourseMaterial.objects.create(
            teacher=cls.teacher, title="IR 2", file="course_materials/IR2.pdf"
        )

    def setUp(self):
        self.client.force_login(self.teacher)
        self.search_url = reverse("semantic_search", args=[self.lecture.pk])
        self.save_url = reverse("save_search_draft", args=[self.lecture.pk])

    def _token_from_search(self):
        with patch("accounts.views.search_chunks", return_value=[self.CHUNK]):
            response = self.client.post(self.search_url, {"question": "BSBI"})
        self.assertContains(response, "Save draft")
        return re.search(r'name="draft_token" value="([^"]+)"', response.content.decode()).group(1)

    def test_one_answer_uses_only_its_closed_supporting_excerpt(self):
        with patch("accounts.views.search_chunks", return_value=["SPIMI: Single-pass in-memory indexing.", self.CHUNK, self.CHUNK]) as search:
            response = self.client.post(self.search_url, {"question": "What is BSBI?"})
        search.assert_called_once_with(self.lecture, "What is BSBI?")
        self.assertContains(response, "Blocked sort-based indexing.")
        self.assertContains(response, 'class="answer-source"', count=1)
        self.assertContains(response, '<details class="answer-source">')
        self.assertContains(response, 'name="draft_token"', count=1)
        self.assertNotContains(response, "Single-pass in-memory indexing")

    def test_unsupported_question_has_no_answer_or_new_draft(self):
        with patch("accounts.views.search_chunks", return_value=[self.CHUNK]):
            response = self.client.post(self.search_url, {"question": "How does BSBI handle invalid records?"})
        self.assertContains(response, "No supported answer found in this lecture.")
        self.assertNotContains(response, 'name="draft_token"')
        self.assertNotContains(response, 'class="answer-source"')

    def test_save_and_reopen_after_login(self):
        token = self._token_from_search()
        response = self.client.post(self.save_url, {"draft_token": token}, follow=True)
        self.assertContains(response, "Draft saved.")
        self.client.logout()
        self.client.force_login(self.teacher)
        response = self.client.get(self.search_url)
        draft = SavedQuestionDraft.objects.get(material=self.lecture)
        self.assertIn("Blocked sort-based indexing", draft.answer)
        self.assertEqual(draft.source_excerpt, self.CHUNK)
        self.assertEqual(draft.origin, SavedQuestionDraft.Origin.SEMANTIC)
        for value in (draft.question, draft.answer, draft.source_excerpt):
            self.assertContains(response, value)
        self.assertNotContains(
            self.client.get(reverse("semantic_search", args=[self.second_lecture.pk])),
            draft.question,
        )

    def test_repeat_click_does_not_duplicate(self):
        token = self._token_from_search()
        self.client.post(self.save_url, {"draft_token": token})
        response = self.client.post(self.save_url, {"draft_token": token}, follow=True)
        self.assertContains(response, "This draft is already saved.")
        self.assertEqual(SavedQuestionDraft.objects.count(), 1)

    def test_invalid_token_is_not_saved(self):
        response = self.client.post(self.save_url, {"draft_token": "invalid"}, follow=True)
        self.assertContains(response, "This draft could not be saved.")
        self.assertFalse(SavedQuestionDraft.objects.exists())

    def test_draft_cannot_move_to_another_lecture(self):
        token = self._token_from_search()
        other_save = reverse("save_search_draft", args=[self.second_lecture.pk])
        self.assertEqual(self.client.post(other_save, {"draft_token": token}).status_code, 403)
        self.assertFalse(SavedQuestionDraft.objects.exists())

    def test_save_and_view_are_teacher_owner_only(self):
        token = self._token_from_search()
        self.assertEqual(self.client.get(self.save_url).status_code, 405)
        self.client.force_login(self.other)
        self.assertEqual(self.client.post(self.save_url, {"draft_token": token}).status_code, 404)
        self.assertEqual(self.client.get(self.search_url).status_code, 404)
        self.client.force_login(self.student)
        self.assertEqual(self.client.post(self.save_url, {"draft_token": token}).status_code, 403)
        self.assertFalse(SavedQuestionDraft.objects.exists())

    def test_save_requires_csrf_token(self):
        client = Client(enforce_csrf_checks=True)
        client.force_login(self.teacher)
        token = self._token_from_search()
        self.assertEqual(client.post(self.save_url, {"draft_token": token}).status_code, 403)
        self.assertFalse(SavedQuestionDraft.objects.exists())


    def test_saved_lists_split_by_origin_and_type_but_review_combines_them(self):
        origin = SavedQuestionDraft.Origin
        kind = SavedQuestionDraft.Kind
        rows = (
            ("Search row", origin.SEMANTIC, kind.ESSAY),
            ("MCQ row", origin.LEGACY, kind.MCQ),
            ("TF row", origin.GENERATED, kind.TRUE_FALSE),
            ("Generated written row", origin.GENERATED, kind.ESSAY),
            ("Unknown written row", origin.LEGACY, kind.ESSAY),
        )
        for i, (question, source, question_kind) in enumerate(rows):
            SavedQuestionDraft.objects.create(
                material=self.lecture, question=question, answer="Example", source_excerpt="",
                origin=source, kind=question_kind, fingerprint=str(i),
            )
        search = self.client.get(self.search_url)
        generate = self.client.get(reverse("generate_questions", args=[self.lecture.pk]))
        review = self.client.get(reverse("review_questions", args=[self.lecture.pk]))
        self.assertContains(search, '<details class="answer-source draft-save">')
        self.assertContains(search, "Search row")
        self.assertNotContains(generate, "Search row")
        self.assertNotContains(generate, "Unknown written row")
        for question, _, _ in rows:
            self.assertContains(review, question)
            if question != "Search row":
                self.assertNotContains(search, question)
        grouped = {group["kind"]: [q.question for q in group["questions"]] for group in generate.context["saved_groups"]}
        self.assertEqual(grouped, {kind.MCQ: ["MCQ row"], kind.TRUE_FALSE: ["TF row"], kind.ESSAY: ["Generated written row"]})
