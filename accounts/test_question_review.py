
import io
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import chromadb
import pymupdf
from docx import Document
from pptx import Presentation
from pptx.util import Inches
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from .models import CourseMaterial, Profile, SavedQuestionDraft
from .views import _draft_fingerprint


class QuestionReviewTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.teacher = User.objects.create_user(username="review_owner")
        cls.other = User.objects.create_user(username="different_teacher")
        cls.student = User.objects.create_user(username="review_student")
        for user, role in ((cls.teacher, "teacher"), (cls.other, "teacher"), (cls.student, "student")):
            Profile.objects.create(user=user, role=role)
        cls.material = CourseMaterial.objects.create(
            teacher=cls.teacher, title="Inherited IR lecture", file="sample.pdf"
        )
        cls.second = CourseMaterial.objects.create(
            teacher=cls.teacher, title="Other lecture", file="sample.docx"
        )
        cls.draft = SavedQuestionDraft.objects.create(
            material=cls.material,
            question="What is BSBI?",
            answer="Blocked sort-based indexing.",
            source_excerpt="BSBI: Blocked sort-based indexing.",
            fingerprint=_draft_fingerprint("What is BSBI?", "Blocked sort-based indexing."),
        )

    def setUp(self):
        self.client.force_login(self.teacher)
        self.list_url = reverse("review_questions", args=[self.material.pk])
        self.action_url = reverse("review_question", args=[self.material.pk, self.draft.pk])

    def test_edit_approve_exclude_and_restore(self):
        self.assertContains(self.client.get(self.list_url), self.draft.source_excerpt)
        edit = {"action": "edit", "question": "What does BSBI stand for?", "answer": self.draft.answer}
        self.assertContains(self.client.post(self.action_url, edit, follow=True), "Changes saved.")
        self.draft.refresh_from_db()
        self.assertEqual(self.draft.question, edit["question"])
        self.assertEqual(self.draft.source_excerpt, "BSBI: Blocked sort-based indexing.")
        for action, status in (("approve", "approved"), ("exclude", "excluded"), ("restore", "draft")):
            self.client.post(self.action_url, {"action": action})
            self.draft.refresh_from_db()
            self.assertEqual(self.draft.status, status)
            self.assertContains(self.client.get(self.list_url), self.draft.get_status_display())
        self.assertEqual(SavedQuestionDraft.objects.count(), 1)

    def test_editing_approved_question_returns_it_to_draft(self):
        self.client.post(self.action_url, {"action": "approve"})
        edit = {"action": "edit", "question": self.draft.question, "answer": "Blocked sort-based indexing (BSBI)."}
        self.client.post(self.action_url, edit)
        self.draft.refresh_from_db()
        self.assertEqual(self.draft.status, "draft")
        self.assertEqual(self.draft.answer, edit["answer"])

    def test_empty_or_duplicate_edit_preserves_saved_question(self):
        dupe = SavedQuestionDraft.objects.create(
            material=self.material, question="Another question?", answer="Another answer.",
            source_excerpt="Original source.", fingerprint=_draft_fingerprint("Another question?", "Another answer.")
        )
        for question, answer, notice in (
            ("  ", "Any answer", "Enter a question"),
            (dupe.question, dupe.answer, "already saved"),
        ):
            response = self.client.post(
                self.action_url, {"action": "edit", "question": question, "answer": answer}, follow=True
            )
            self.assertContains(response, notice)
        self.draft.refresh_from_db()
        self.assertEqual(self.draft.question, "What is BSBI?")

    def test_permissions_and_material_scope(self):
        foreign_route = reverse("review_question", args=[self.second.pk, self.draft.pk])
        self.assertEqual(self.client.post(foreign_route, {"action": "approve"}).status_code, 404)
        self.assertEqual(self.client.get(self.action_url).status_code, 405)
        self.client.force_login(self.other)
        self.assertEqual(self.client.get(self.list_url).status_code, 404)
        self.assertEqual(self.client.post(self.action_url, {"action": "approve"}).status_code, 404)
        self.client.force_login(self.student)
        self.assertEqual(self.client.get(self.list_url).status_code, 403)
        self.assertEqual(self.client.post(self.action_url, {"action": "approve"}).status_code, 403)
        self.draft.refresh_from_db()
        self.assertEqual(self.draft.status, "draft")

    def test_full_workflow_with_pdf_docx_and_pptx_text(self):
        fact = "BSBI: Blocked sort-based indexing."
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((40, 50), fact)
            pdf_bytes = pdf.tobytes()
        word = Document()
        word.add_paragraph(fact)
        docx = io.BytesIO()
        word.save(docx)
        slide_deck = Presentation()
        slide = slide_deck.slides.add_slide(slide_deck.slide_layouts[6])
        slide.shapes.add_textbox(Inches(1), Inches(1), Inches(6), Inches(1)).text = fact
        pptx = io.BytesIO()
        slide_deck.save(pptx)
        isolated_collection = chromadb.EphemeralClient().create_collection(name="review_" + uuid4().hex)
        with TemporaryDirectory() as media, override_settings(MEDIA_ROOT=media), patch(
            "accounts.vector_store.collection", isolated_collection
        ):
            for suffix, data in (("pdf", pdf_bytes), ("docx", docx.getvalue()), ("pptx", pptx.getvalue())):
                with self.subTest(format=suffix):
                    upload = self.client.post(reverse("upload_material"), {
                        "title": suffix, "file": SimpleUploadedFile(f"lecture.{suffix}", data)
                    }, follow=True)
                    self.assertContains(upload, "Course material uploaded successfully!")
                    material = CourseMaterial.objects.get(title=suffix)
                    args = [material.pk]
                    processed = self.client.get(reverse("process_material", args=args))
                    self.assertContains(processed, fact)
                    self.assertEqual(len(isolated_collection.get(where={"material_id": material.pk})["ids"]), 1)
                    results = self.client.post(reverse("semantic_search", args=args), {"question": "BSBI"})
                    self.assertContains(results, "Save draft")
                    token = re.search(r'name="draft_token" value="([^"]+)"', results.content.decode()).group(1)
                    self.assertContains(self.client.post(
                        reverse("save_search_draft", args=args), {"draft_token": token}, follow=True
                    ), "Draft saved.")
                    draft = SavedQuestionDraft.objects.get(material=material)
                    self.assertEqual(draft.source_excerpt, fact)
                    review_url = reverse("review_questions", args=args)
                    self.assertContains(self.client.get(review_url), draft.question)
                    self.client.post(
                        reverse("review_question", args=[material.pk, draft.pk]), {"action": "approve"}
                    )
                    draft.refresh_from_db()
                    self.assertEqual(draft.status, "approved")

