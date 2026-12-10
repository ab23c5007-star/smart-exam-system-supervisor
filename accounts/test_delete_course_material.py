from datetime import date
from decimal import Decimal
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import chromadb
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase
from django.urls import reverse

from .models import CourseMaterial, ExamPrintSettings, Profile, SavedQuestionDraft


class DeleteCourseMaterialTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.owner = User.objects.create_user(username="delete_owner")
        cls.other = User.objects.create_user(username="delete_other")
        cls.student = User.objects.create_user(username="delete_student")
        for user, role in ((cls.owner, "teacher"), (cls.other, "teacher"), (cls.student, "student")):
            Profile.objects.create(user=user, role=role)

    def test_only_confirmed_delete_clears_target_and_dependencies(self):
        with TemporaryDirectory() as media, self.settings(MEDIA_ROOT=media):
            source = CourseMaterial.objects.create(
                teacher=self.owner, title="Lecture to remove",
                file=SimpleUploadedFile("first.pdf", b"%PDF-test1"),
            )
            keep = CourseMaterial.objects.create(
                teacher=self.owner, title="Lecture to keep",
                file=SimpleUploadedFile("second.pdf", b"%PDF-test2"),
            )
            source_id = source.pk
            collection = chromadb.EphemeralClient().create_collection(name="delete_" + uuid4().hex)
            collection.add(ids=["remove", "keep"], embeddings=[[1., 0.], [0., 1.]],
                           metadatas=[{"material_id": source_id}, {"material_id": keep.pk}])
            draft = SavedQuestionDraft.objects.create(
                material=source, question="A test question?", answer="Answer",
                fingerprint="test", status="approved", exam_marks=Decimal("20"),
            )
            details = ExamPrintSettings.objects.create(
                material=source, subject="Subject", instructor="Instructor",
                exam_date=date(2027, 1, 1), duration_minutes=60, total_marks=Decimal("20"),
            )
            url = reverse("delete_course_material", args=[source_id])
            self.client.force_login(self.owner)
            with patch("accounts.vector_store.collection", collection):
                self.assertContains(self.client.get(reverse("teacher_dashboard")), url)
                self.assertContains(self.client.get(url), "Delete Lecture Permanently")
                self.client.post(url, {})
                self.assertTrue(CourseMaterial.objects.filter(pk=source_id).exists())
                self.assertEqual(collection.count(), 2)
                page = self.client.post(url, {"confirm": "delete"}, follow=True)
                self.assertContains(page, "Lecture deleted.")
                self.assertNotContains(page, "Lecture to remove")
                self.assertContains(page, "Lecture to keep")
                self.assertEqual(self.client.get(reverse("review_questions", args=[source_id])).status_code, 404)
            self.assertFalse(CourseMaterial.objects.filter(pk=source_id).exists())
            self.assertFalse(SavedQuestionDraft.objects.filter(pk=draft.pk).exists())
            self.assertFalse(ExamPrintSettings.objects.filter(pk=details.pk).exists())
            self.assertEqual(collection.get()["ids"], ["keep"])
            self.assertFalse(source.file.storage.exists(source.file.name))
            self.assertTrue(keep.file.storage.exists(keep.file.name))

    def test_permission_csrf_and_index_failure_leave_the_lecture_alone(self):
        source = CourseMaterial.objects.create(teacher=self.owner, title="Protected", file="course_materials/dummy.pdf")
        url = reverse("delete_course_material", args=[source.pk])
        for user, status in ((self.other, 404), (self.student, 403)):
            self.client.force_login(user)
            self.assertEqual(self.client.get(url).status_code, status)
            self.assertEqual(self.client.post(url, {"confirm":"delete"}).status_code, status)
        client = Client(enforce_csrf_checks=True)
        client.force_login(self.owner)
        self.assertEqual(client.post(url, {"confirm":"delete"}).status_code, 403)
        self.client.force_login(self.owner)
        with patch("accounts.views.delete_material_chunks", side_effect=OSError("unavailable")), self.assertLogs("accounts.views", level="ERROR"):
            response = self.client.post(url, {"confirm":"delete"}, follow=True)
        self.assertContains(response, "The lecture was not deleted.")
        self.assertTrue(CourseMaterial.objects.filter(pk=source.pk).exists())
