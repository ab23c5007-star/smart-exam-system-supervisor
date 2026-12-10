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
