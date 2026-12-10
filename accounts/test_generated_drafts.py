
from html import unescape
import io
import re

from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

from .models import CourseMaterial, Profile, SavedQuestionDraft
from .views import _draft_fingerprint


class GeneratedDraftTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.teacher = User.objects.create_user(username="batch_teacher")
        cls.other = User.objects.create_user(username="batch_other")
        Profile.objects.create(user=cls.teacher, role="teacher")
        Profile.objects.create(user=cls.other, role="teacher")
        cls.material = CourseMaterial.objects.create(teacher=cls.teacher, title="Lecture", file="example.pdf")
        cls.second_material = CourseMaterial.objects.create(teacher=cls.teacher, title="Other lecture", file="other.docx")

    def setUp(self):
        self.client.force_login(self.teacher)

    def test_upload_generate_save_review_each_file_type(self):
        import chromadb
        import pymupdf
        from docx import Document
        from pptx import Presentation
        from pptx.util import Inches
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from uuid import uuid4

        facts = [
            "BSBI: Blocked sort-based indexing",
            "SPIMI: Single-pass in-memory indexing",
            "Disk seeks: No data is transferred while the disk head is being positioned.",
            "Earlybird: Real-time search at Twitter.",
            "Term-partitioned: one machine handles a subrange of terms.",
            "Document-partitioned: one machine handles a subrange of documents.",
            "Block sizes: 8KB to 256 KB",
            "Caching is defined as saving requested data for future use.",
            "Sharding is defined as dividing records across multiple machines.",
            "Compression is defined as reducing the space required to store text.",
        ]
        with pymupdf.open() as doc:
            page = doc.new_page()
            for i, fact in enumerate(facts):
                page.insert_text((40, 60 + i * 18), fact)
            pdf = doc.tobytes()
        word = Document()
        for fact in facts:
            word.add_paragraph(fact)
        docx = io.BytesIO()
        word.save(docx)
        slides = Presentation()
        slide = slides.slides.add_slide(slides.slide_layouts[6])
        slide.shapes.add_textbox(Inches(1), Inches(1), Inches(8), Inches(4)).text = "\n".join(facts)
        pptx = io.BytesIO()
        slides.save(pptx)
        collection = chromadb.EphemeralClient().create_collection(name="batch_" + uuid4().hex)
        with TemporaryDirectory() as media, self.settings(MEDIA_ROOT=media), patch("accounts.vector_store.collection", collection):
            for suffix, data in (("pdf", pdf), ("docx", docx.getvalue()), ("pptx", pptx.getvalue())):
                with self.subTest(file_format=suffix):
                    response = self.client.post(reverse("upload_material"), {
                        "title": suffix, "file": SimpleUploadedFile(f"lecture.{suffix}", data),
                    }, follow=True)
                    self.assertContains(response, "Course material uploaded successfully!")
                    material = CourseMaterial.objects.get(title=suffix)
                    args = [material.pk]
                    generated = self.client.post(reverse("generate_questions", args=args), {
                        "mcq_count": 1, "tf_count": 2, "essay_count": 1,
                    })
                    self.assertContains(generated, "Save selected drafts")
                    tokens = [unescape(t) for t in re.findall(r'name="draft_tokens" value="([^"]+)"', generated.content.decode())]
                    self.assertEqual(len(tokens), 4)
                    save_url = reverse("save_generated_drafts", args=args)
                    wrong_target = reverse("save_generated_drafts", args=[self.second_material.pk])
                    self.assertEqual(self.client.post(wrong_target, {"draft_tokens": tokens}).status_code, 403)
                    review = self.client.post(save_url, {"draft_tokens": tokens}, follow=True)
                    self.assertContains(review, "Saved 4 draft(s).")
                    self.assertContains(review, "Multiple choice")
                    self.assertContains(review, "True / False")
                    self.assertContains(review, "Short answer")
                    self.assertContains(review, 'name="option_A"')
                    self.assertContains(review, 'name="correction"')
                    stored = material.saved_question_drafts
                    mcq = stored.get(kind="mcq")
                    self.assertEqual(len(set(mcq.options)), 4)
                    self.assertIn(mcq.answer, mcq.options)
                    self.assertTrue(mcq.source_excerpt or stored.get(kind="essay").source_excerpt)
                    self.assertTrue(stored.get(kind="true_false", answer="False").correction)
                    self.assertEqual(stored.get(kind="essay").status, "draft")
                    self.assertContains(self.client.post(save_url, {"draft_tokens": tokens}, follow=True), "Already saved: 4.")
                    self.assertEqual(stored.count(), 4)
                    repeated = self.client.post(reverse("generate_questions", args=args), {
                        "mcq_count": 1, "tf_count": 2, "essay_count": 1,
                    })
                    self.assertContains(repeated, "Previously saved matches skipped: 4")
                    self.assertGreater(repeated.context["new_draft_count"], 0)
                    known = set(stored.values_list("fingerprint", flat=True))
                    for group in repeated.context["draft_groups"]:
                        for item in group["items"]:
                            self.assertNotIn(_draft_fingerprint(item["question"], item["answer"], item["kind"]), known)
                    self.assertEqual(stored.count(), 4)

    def test_upload_rejects_corrupt_or_blank_file_and_refresh_does_not_upload_again(self):
        from tempfile import TemporaryDirectory
        from docx import Document

        url = reverse("upload_material")
        blank = io.BytesIO()
        Document().save(blank)
        readable = io.BytesIO()
        doc = Document()
        doc.add_paragraph("A readable sample for the teacher workspace.")
        doc.save(readable)
        before = CourseMaterial.objects.count()
        with TemporaryDirectory() as media, self.settings(MEDIA_ROOT=media):
            for filename, data in (
                ("bad.pdf", b"%PDF-not-a-document"),
                ("bad.docx", b"PK-invalid"),
                ("bad.pptx", b"PK-invalid"),
                ("blank.docx", blank.getvalue()),
            ):
                response = self.client.post(url, {"title": filename, "file": SimpleUploadedFile(filename, data)})
                self.assertContains(response, "Upload could not be completed")
                expected = {
                    "bad.pdf": "Could not read the PDF",
                    "bad.docx": "Could not read the Word file",
                    "bad.pptx": "Could not read the PowerPoint file",
                    "blank.docx": "No readable text found in Word file",
                }[filename]
                self.assertContains(response, expected)
                self.assertEqual(CourseMaterial.objects.count(), before)
            response = self.client.post(url, {"title": "Good upload", "file": SimpleUploadedFile("readable.docx", readable.getvalue())})
            self.assertRedirects(response, url, fetch_redirect_response=False)
            self.assertContains(self.client.get(url), "Course material uploaded successfully!")
            self.assertNotContains(self.client.get(url), "Course material uploaded successfully!")
            self.assertEqual(CourseMaterial.objects.count(), before + 1)

    def test_no_questions_for_one_type_does_not_hide_other_types(self):
        from unittest.mock import patch

        source = (
            "Caching is defined as saving requested data for future use.\n"
            "Sharding is defined as dividing records across multiple machines."
        )
        url = reverse("generate_questions", args=[self.material.pk])
        with patch("accounts.views.read_course_file", return_value={"text": source}), \
                patch("accounts.views.save_chunks", return_value=1), \
                patch("accounts.views.search_chunks", return_value=[]):
            page = self.client.post(url, {"mcq_count": 2, "tf_count": 1, "essay_count": 2})
        self.assertContains(page, "0 of 2 requested new questions.")
        self.assertContains(page, "No new questions of this type met the checks for this lecture.", count=1)
        self.assertContains(page, "1 of 2 requested new questions.")
        self.assertContains(page, "Save selected drafts")
        self.assertEqual(page.context["new_draft_count"], 2)
        self.assertEqual(self.material.saved_question_drafts.count(), 0)

    def test_repeat_shows_zero_when_saved_fact_is_the_only_candidate(self):
        from unittest.mock import patch

        source = "\u2022 Block sizes: 8KB to 256 KB."
        url = reverse("generate_questions", args=[self.material.pk])
        with patch("accounts.views.read_course_file", return_value={"text": source}),                 patch("accounts.views.save_chunks", return_value=1),                 patch("accounts.views.search_chunks", return_value=[]):
            first = self.client.post(url, {"mcq_count": 1})
            self.assertContains(first, "New drafts: 1")
            self.assertContains(first, "Previously saved matches skipped: 0")
            token = first.context["draft_groups"][0]["items"][0]["save_token"]
            self.client.post(reverse("save_generated_drafts", args=[self.material.pk]), {"draft_tokens": [token]})

            repeated = self.client.post(url, {"mcq_count": 1, "essay_count": 1})
            self.assertContains(repeated, "New drafts: 0")
            self.assertContains(repeated, "Previously saved matches skipped: 1")
            self.assertContains(repeated, "0 of 1 requested new questions.", count=2)
            self.assertNotContains(repeated, "Save selected drafts")
            self.assertEqual(self.material.saved_question_drafts.count(), 1)

            other = self.client.post(reverse("generate_questions", args=[self.second_material.pk]), {"mcq_count": 1})
            self.assertContains(other, "New drafts: 1")
            self.assertContains(other, "Previously saved matches skipped: 0")

    def test_review_edits_option_and_correct_key(self):
        row = SavedQuestionDraft.objects.create(
            material=self.material, kind="mcq", question="What is BSBI?", answer="First",
            options=["First", "Second", "Third", "Fourth"], source_excerpt="Source text",
            fingerprint=_draft_fingerprint("What is BSBI?", "First", "mcq"),
        )
        url = reverse("review_question", args=[self.material.pk, row.pk])
        payload = {
            "action": "edit", "question": row.question, "answer": "B",
            "option_A": "First", "option_B": "Changed", "option_C": "Third", "option_D": "Fourth",
        }
        self.assertContains(self.client.post(url, payload, follow=True), "Changes saved.")
        row.refresh_from_db()
        self.assertEqual(row.answer, "Changed")
        self.assertEqual(row.answer_key, "B")
        self.assertEqual(row.source_excerpt, "Source text")
        self.assertEqual(row.status, "draft")
        payload["option_A"] = "Changed"
        self.assertContains(self.client.post(url, payload, follow=True), "Enter four different options")
        row.refresh_from_db()
        self.assertEqual(row.options[0], "First")

    def test_invalid_batch_cannot_save_anything(self):
        url = reverse("save_generated_drafts", args=[self.material.pk])
        response = self.client.post(url, {"draft_tokens": ["invalid"]}, follow=True)
        self.assertContains(response, "could not be verified")
        self.client.force_login(self.other)
        self.assertEqual(self.client.post(url, {"draft_tokens": ["invalid"]}).status_code, 404)
        self.assertFalse(SavedQuestionDraft.objects.exists())

