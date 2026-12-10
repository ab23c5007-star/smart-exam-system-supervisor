from decimal import Decimal
from hashlib import sha256
import json
import logging
from pathlib import Path
import re
from secrets import token_urlsafe

from django.shortcuts import render, redirect, get_object_or_404
from django.contrib import messages
from django.core import signing
from django import forms
from django.db import IntegrityError, transaction
from django.db.models import Count
from django.views.decorators.http import require_safe, require_http_methods
from django.urls import reverse
from django.views.decorators.http import require_POST
from django.contrib.auth import authenticate, get_user_model, login, logout
from django.contrib.auth.decorators import login_required
from django.core.exceptions import ObjectDoesNotExist
from django.http import FileResponse, Http404, HttpResponseBadRequest, HttpResponseForbidden
from django.utils.text import slugify
from django.utils.crypto import constant_time_compare, salted_hmac
from django.utils import timezone
from django.views.decorators.cache import never_cache

from nltk.tokenize import PunktSentenceTokenizer, sent_tokenize
from nltk.tokenize.punkt import PunktParameters

from .models import CourseMaterial, ExamPrintSettings, SavedQuestionDraft
from .question_export import EXAM_QUESTION_SECTIONS, build_review_docx, exam_question_groups, exam_marks_issue, format_marks
from .vector_store import delete_material_chunks, save_chunks, search_chunks
from .question_quality import make_assessment_drafts
from .question_generator import _term_key
from .search_questions import make_search_cards
from .file_reader import MAX_FILE_SIZE, read_course_file, validate_readable_upload
from .practice_references import PracticeReferences
from .practice_report import build_practice_result_pdf

logger = logging.getLogger(__name__)


# ---------------------------------
# Text Helpers
# ---------------------------------
def normalize_source_text(text):
    """Normalize whitespace for checking that retrieved text belongs to a file."""
    return re.sub(r"\s+", " ", str(text or "")).strip().casefold()


# ---------------------------------
# Get User Role
# ---------------------------------
def get_user_role(user):
    try:
        return user.profile.role
    except ObjectDoesNotExist:
        return None


# ---------------------------------
# Teacher Login
# ---------------------------------
def teacher_login(request):
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "")

        user = authenticate(
            request,
            username=username,
            password=password
        )

        if user is None:
            return render(
                request,
                "teacher_login.html",
                {"error": "Invalid username or password."}
            )

        if get_user_role(user) != "teacher":
            return render(
                request,
                "teacher_login.html",
                {"error": "This account is not a teacher account."}
            )

        login(request, user)
        return redirect("teacher_dashboard")

    return render(request, "teacher_login.html")


# ---------------------------------
# Teacher Dashboard
# ---------------------------------
@login_required(login_url="teacher_login")
def teacher_dashboard(request):
    if get_user_role(request.user) != "teacher":
        return HttpResponseForbidden("Teachers only.")

    materials = CourseMaterial.objects.filter(
        teacher=request.user
    ).order_by("-uploaded_at")

    return render(
        request,
        "teacher_dashboard.html",
        {"materials": materials}
    )


@login_required(login_url="teacher_login")
@require_http_methods(["GET", "HEAD", "POST"])
@never_cache
def delete_course_material(request, material_id):
    if get_user_role(request.user) != "teacher":
        return HttpResponseForbidden("Teachers only.")
    owned = CourseMaterial.objects.filter(teacher=request.user)
    if request.method != "POST" or request.POST.get("confirm") != "delete":
        material = get_object_or_404(owned, pk=material_id)
        return render(request, "delete_course_material.html", {
            "material": material,
            "question_count": material.saved_question_drafts.count(),
        })

    with transaction.atomic():
        material = get_object_or_404(owned.select_for_update(), pk=material_id)
        file_name, storage = material.file.name, material.file.storage
        try:
            delete_material_chunks(material.pk)
        except Exception:
            logger.exception("Could not remove indexed chunks for course material %s", material.pk)
            messages.error(request, "The search index could not be cleared. The lecture was not deleted. Please try again.")
            return redirect("teacher_dashboard")
        material.delete()  # Related drafts and print settings cascade.
    if file_name and not CourseMaterial.objects.filter(file=file_name).exists():
        try:
            storage.delete(file_name)
        except OSError:
            logger.exception("Could not remove uploaded copy for course material %s", material_id)
            messages.warning(request, "The lecture was removed from the site, but its uploaded copy could not be cleared from storage.")
            return redirect("teacher_dashboard")
    messages.success(request, "Lecture deleted. Files you downloaded earlier were not changed.")
    return redirect("teacher_dashboard")


# ---------------------------------
# Student Login
# ---------------------------------
@require_http_methods(["GET", "HEAD", "POST"])
@never_cache
def student_login(request):
    if request.method != "POST" and request.user.is_authenticated and get_user_role(request.user) == "student":
        return redirect("student_dashboard")
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "")

        user = authenticate(
            request,
            username=username,
            password=password
        )

        if user is None:
            return render(
                request,
                "student_login.html",
                {"error": "Invalid username or password."}
            )

        if get_user_role(user) != "student":
            return render(
                request,
                "student_login.html",
                {"error": "This account is not a student account."}
            )

        login(request, user)
        return redirect("student_dashboard")

    return render(request, "student_login.html")


# ---------------------------------
# Student Dashboard
# ---------------------------------
def _student_practice_chapters(student):
    return CourseMaterial.objects.filter(
        practice_students=student,
        saved_question_drafts__status=SavedQuestionDraft.Status.APPROVED,
        saved_question_drafts__shared_for_practice=True,
    ).annotate(practice_count=Count("saved_question_drafts")).order_by("-uploaded_at", "-pk")


@login_required(login_url="student_login")
@require_safe
@never_cache
def student_dashboard(request):
    if get_user_role(request.user) != "student":
        return HttpResponseForbidden("Students only.")
    return render(request, "student_dashboard.html", {
        "chapters": _student_practice_chapters(request.user),
        "has_latest_result": _latest_practice_result(request) is not None,
    })


@login_required(login_url="student_login")
@require_POST
@never_cache
def student_logout(request):
    if get_user_role(request.user) != "student":
        return HttpResponseForbidden("Students only.")
    logout(request)
    return redirect("student_login")


class StudentPracticeForm(forms.Form):
    snapshot = forms.CharField(widget=forms.HiddenInput, max_length=64)

    def __init__(self, *args, questions, snapshot, **kwargs):
        super().__init__(*args, **kwargs)
        self.expected_snapshot = snapshot
        self.fields["snapshot"].initial = snapshot
        self.options_by_id = {}
        for q in questions:
            if q.kind == SavedQuestionDraft.Kind.ESSAY:
                field = forms.CharField(
                    max_length=2000, label=q.question,
                    widget=forms.Textarea(attrs={"rows": 3, "placeholder": "Write your answer"}),
                )
            else:
                options = q.options if q.kind == SavedQuestionDraft.Kind.MCQ else ["True", "False"]
                self.options_by_id[q.pk] = options
                field = forms.ChoiceField(
                    label=q.question, widget=forms.RadioSelect,
                    choices=[(str(i), option) for i, option in enumerate(options)],
                )
            self.fields[f"answer_{q.pk}"] = field

    def clean_snapshot(self):
        value = self.cleaned_data["snapshot"]
        if not constant_time_compare(value, self.expected_snapshot):
            raise forms.ValidationError("The shared questions changed. Reload the practice page and try again.")
        return value


@login_required(login_url="student_login")
@require_http_methods(["GET", "HEAD", "POST"])
@never_cache
def student_practice(request, material_id):
    if get_user_role(request.user) != "student":
        return HttpResponseForbidden("Students only.")
    chapter = get_object_or_404(_student_practice_chapters(request.user), pk=material_id)
    questions = list(chapter.saved_question_drafts.filter(
        status=SavedQuestionDraft.Status.APPROVED, shared_for_practice=True,
    ).order_by("pk"))
    if not questions:
        raise Http404
    signature_payload = json.dumps([
        request.user.pk, chapter.pk,
        [(q.pk, q.fingerprint, q.options, q.correction) for q in questions],
    ])
    snapshot = salted_hmac("student-practice-v1", signature_payload, algorithm="sha256").hexdigest()
    form = StudentPracticeForm(
        request.POST if request.method == "POST" else None, questions=questions, snapshot=snapshot,
    )
    rows = [{"kind": q.get_kind_display(), "field": form[f"answer_{q.pk}"]} for q in questions]
    results = None
    if request.method == "POST" and form.is_valid():
        results = []
        references = None
        tried_references = False
        for q in questions:
            entered = form.cleaned_data[f"answer_{q.pk}"]
            written = q.kind == SavedQuestionDraft.Kind.ESSAY
            chosen = entered if written else form.options_by_id[q.pk][int(entered)]
            correct = None if written else chosen == q.answer
            location = ""
            if correct is False:
                if not tried_references:
                    tried_references = True
                    if chapter.file:
                        try:
                            references = PracticeReferences(
                                read_course_file(chapter.file.path), Path(chapter.file.name).suffix.lower(),
                            )
                        except (ValueError, OSError):
                            logger.info("Practice source unavailable for chapter %s", chapter.pk)
                if references:
                    location = references.locate(q)
            results.append({
                "question": q.question, "chosen": chosen, "answer": q.answer,
                "correction": q.correction, "written": written, "correct": correct,
                "review_location": location,
            })
    completed = results or []
    objective_count = sum(not row["written"] for row in completed)
    correct_count = sum(row["correct"] is True for row in completed)
    written_count = sum(row["written"] for row in completed)
    review = [
        {"number": number, "location": row["review_location"]}
        for number, row in enumerate(completed, start=1) if row["correct"] is False
    ]
    report_token = ""
    if results is not None:
        report_token = token_urlsafe(18)
        reports = request.session.get("practice_result_downloads", {})
        # Only the latest few results in this login session, not a grading record.
        reports = dict(list(reports.items())[-4:])
        reports[report_token] = {
            "student_id": request.user.pk, "chapter_id": chapter.pk,
            "correct_count": correct_count, "objective_count": objective_count,
            "incorrect_count": len(review), "written_count": written_count, "review": review,
            "completed_at": timezone.localtime().strftime("%Y-%m-%d %H:%M %Z"),
        }
        request.session["practice_result_downloads"] = reports
    return render(request, "student_practice.html", {
        "chapter": chapter, "form": form, "rows": rows, "results": results,
        "objective_count": objective_count, "correct_count": correct_count,
        "written_count": written_count, "wrong_question_numbers": [item["number"] for item in review],
        "report_token": report_token,
    })


def _latest_practice_result(request):
    reports = request.session.get("practice_result_downloads", {})
    owned = [(token, result) for token, result in reports.items() if result["student_id"] == request.user.pk]
    chapters = request.user.practice_chapters.in_bulk(result["chapter_id"] for _, result in owned)
    return next(
        ((token, result, chapters[result["chapter_id"]]) for token, result in reversed(owned)
         if result["chapter_id"] in chapters),
        None,
    )


@login_required(login_url="student_login")
@require_safe
@never_cache
def latest_student_practice_result(request):
    if get_user_role(request.user) != "student":
        return HttpResponseForbidden("Students only.")
    latest = _latest_practice_result(request)
    if latest is None:
        messages.info(request, "There is no practice result in this login session yet.")
        return redirect("student_dashboard")
    token, result, chapter = latest
    return render(request, "student_latest_result.html", {"report_token": token, "result": result, "chapter": chapter})


@login_required(login_url="student_login")
@require_safe
@never_cache
def download_student_practice_result(request, material_id, token):
    if get_user_role(request.user) != "student":
        return HttpResponseForbidden("Students only.")
    chapter = get_object_or_404(
        CourseMaterial.objects.filter(practice_students=request.user), pk=material_id,
    )
    result = request.session.get("practice_result_downloads", {}).get(token)
    if not result or (result["student_id"], result["chapter_id"]) != (request.user.pk, chapter.pk):
        raise Http404
    pdf = build_practice_result_pdf(chapter.title, request.user.get_username(), result)
    chapter_slug = (slugify(chapter.title, allow_unicode=True)[:65] or f"chapter-{chapter.pk}")
    return FileResponse(
        pdf, as_attachment=request.GET.get("view") != "inline",
        filename=f"{chapter_slug}-practice-result.pdf", content_type="application/pdf",
    )


# ---------------------------------
# Upload Course Material
# Supports PDF, DOCX, PPTX
# ---------------------------------
@login_required(login_url="teacher_login")
def upload_material(request):
    if get_user_role(request.user) != "teacher":
        return HttpResponseForbidden("Teachers only.")

    if request.method == "POST":
        title = request.POST.get("title", "").strip()
        uploaded_file = request.FILES.get("file")

        if not title or not uploaded_file:
            return render(
                request,
                "upload_material.html",
                {"error": "Please provide a title and a file."}
            )

        allowed_extensions = (".pdf", ".docx", ".pptx")
        if not uploaded_file.name.lower().endswith(allowed_extensions):
            return render(
                request,
                "upload_material.html",
                {"error": "Only PDF, DOCX, and PPTX files are supported."}
            )

        if uploaded_file.size > MAX_FILE_SIZE:
            return render(
                request,
                "upload_material.html",
                {"error": "File must be 20 MB or smaller."}
            )

        extension = uploaded_file.name.lower().rsplit(".", 1)[-1]
        file_signature = uploaded_file.read(8)
        uploaded_file.seek(0)

        if extension == "pdf":
            if not file_signature.startswith(b"%PDF-"):
                return render(
                    request,
                    "upload_material.html",
                    {"error": "The uploaded PDF file is invalid."}
                )
        elif extension in ("docx", "pptx"):
            if not file_signature.startswith(b"PK"):
                return render(
                    request,
                    "upload_material.html",
                    {"error": "The uploaded Word or PowerPoint file is invalid."}
                )

        try:
            validate_readable_upload(uploaded_file)
        except ValueError as error:
            return render(request, "upload_material.html", {"error": str(error)})
        except OSError:
            logger.exception("Temporary upload validation failed.")
            return render(request, "upload_material.html", {
                "error": "The file could not be checked. Please try again.",
            })

        CourseMaterial.objects.create(teacher=request.user, title=title, file=uploaded_file)
        messages.success(request, "Course material uploaded successfully!")
        return redirect("upload_material")

    return render(request, "upload_material.html")


# ---------------------------------
# Split Text into Chunks
# ---------------------------------
def split_text_into_chunks(text, chunk_size=500):
    """Split extracted text into sentence-aware chunks of approximately chunk_size words."""
    if text is None:
        return []

    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    if not text.strip():
        return []

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    normalized_text = (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\x0c", "\n\n")
        .replace("\u00a0", " ")
    )

    fallback_parameters = PunktParameters()
    fallback_parameters.abbrev_types.update(
        {"dr", "mr", "mrs", "ms", "prof", "fig", "eq", "e.g", "i.e", "vs", "etc"}
    )
    fallback_sentence_tokenizer = PunktSentenceTokenizer(fallback_parameters)

    paragraphs = re.split(r"\n[ \t]*\n+", normalized_text)
    sentences = []

    for paragraph in paragraphs:
        paragraph = re.sub(r"[ \t]*\n[ \t]*", " ", paragraph)
        paragraph = re.sub(r"[ \t]+", " ", paragraph).strip()
        if not paragraph:
            continue

        try:
            paragraph_sentences = sent_tokenize(paragraph, language="english")
        except LookupError:
            # Punkt's built-in tokenizer works offline without the punkt_tab data.
            paragraph_sentences = fallback_sentence_tokenizer.tokenize(paragraph)

        sentences.extend(
            sentence.strip()
            for sentence in paragraph_sentences
            if sentence and sentence.strip()
        )

    chunks = []
    current_sentences = []
    current_word_count = 0

    for sentence in sentences:
        sentence_words = sentence.split()
        if not sentence_words:
            continue

        sentence_word_count = len(sentence_words)

        if sentence_word_count > chunk_size:
            if current_sentences:
                chunks.append(" ".join(current_sentences))
                current_sentences = []
                current_word_count = 0

            part_count = (sentence_word_count + chunk_size - 1) // chunk_size
            base_size, extra_words = divmod(sentence_word_count, part_count)
            position = 0

            for part_index in range(part_count):
                part_size = base_size + (1 if part_index < extra_words else 0)
                part = sentence_words[position:position + part_size]
                chunks.append(" ".join(part))
                position += part_size
            continue

        if current_sentences and current_word_count + sentence_word_count > chunk_size:
            chunks.append(" ".join(current_sentences))
            current_sentences = []
            current_word_count = 0

        current_sentences.append(sentence)
        current_word_count += sentence_word_count

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks


# ---------------------------------
# Process Course Material
# Extract Text and Save Embeddings
# ---------------------------------
@login_required(login_url="teacher_login")
def process_material(request, material_id):
    if get_user_role(request.user) != "teacher":
        return HttpResponseForbidden("Teachers only.")

    material = get_object_or_404(
        CourseMaterial,
        id=material_id,
        teacher=request.user
    )

    try:
        result = read_course_file(material.file.path)
        extracted_text = result["text"]
        chunks = split_text_into_chunks(extracted_text)

        if not chunks:
            raise ValueError("No readable text found in the file.")

        saved_count = save_chunks(material, chunks)

        return render(
            request,
            "process_material.html",
            {
                "material": material,
                "extracted_text": extracted_text,
                "chunks": chunks,
                "saved_count": saved_count
            }
        )

    except ValueError as error:
        return render(
            request,
            "process_material.html",
            {
                "material": material,
                "error": str(error),
                "extracted_text": "",
                "chunks": [],
                "saved_count": 0
            }
        )

    except Exception as error:
        return render(
            request,
            "process_material.html",
            {
                "material": material,
                "error": f"Processing failed: {type(error).__name__}: {error}",
                "extracted_text": "",
                "chunks": [],
                "saved_count": 0
            }
        )


# ---------------------------------
# Semantic Search
# ---------------------------------
_SEARCH_DRAFT_SALT = "accounts.semantic-search.draft"
@login_required(login_url="teacher_login")
def semantic_search(request, material_id):
    if get_user_role(request.user) != "teacher":
        return HttpResponseForbidden("Teachers only.")

    material = get_object_or_404(
        CourseMaterial,
        id=material_id,
        teacher=request.user
    )

    question = ""
    results = []

    if request.method == "POST":
        question = request.POST.get("question", "").strip()
        if question:
            results = make_search_cards(question, search_chunks(material, question))
            for result in results:
                if result["draft"]:
                    result["save_token"] = signing.dumps(
                        [request.user.pk, material.pk, result["draft"]["question"],
                         result["draft"]["answer"], result["text"]],
                        salt=_SEARCH_DRAFT_SALT,
                        compress=True,
                    )

    return render(
        request,
        "semantic_search.html",
        {
            "material": material,
            "question": question,
            "results": results,
            "saved_drafts": material.saved_question_drafts.all(),
        }
    )


@login_required(login_url="teacher_login")
@require_POST
def save_search_draft(request, material_id):
    if get_user_role(request.user) != "teacher":
        return HttpResponseForbidden("Teachers only.")

    material = get_object_or_404(CourseMaterial, id=material_id, teacher=request.user)
    saved_url = reverse("semantic_search", args=[material.pk]) + "#saved-drafts"
    token = request.POST.get("draft_token", "")
    try:
        teacher_id, lecture_id, question, answer, excerpt = signing.loads(
            token, salt=_SEARCH_DRAFT_SALT, max_age=3600
        )
    except signing.BadSignature:
        messages.error(request, "This draft could not be saved. Search again and try Save draft.")
        return redirect(saved_url)
    if (teacher_id, lecture_id) != (request.user.pk, material.pk):
        return HttpResponseForbidden("This draft does not belong to this lecture.")

    fingerprint = _draft_fingerprint(question, answer)
    _, created = SavedQuestionDraft.objects.get_or_create(
        material=material,
        fingerprint=fingerprint,
        defaults={"question": question, "answer": answer, "source_excerpt": excerpt},
    )
    messages.success(request, "Draft saved." if created else "This draft is already saved.")
    return redirect(saved_url)


def _draft_fingerprint(question, answer, kind=SavedQuestionDraft.Kind.ESSAY):
    normalized = [normalize_source_text(value) for value in (question, answer)]
    if kind != SavedQuestionDraft.Kind.ESSAY:
        normalized.insert(0, kind)
    return sha256(json.dumps(normalized).encode("utf-8")).hexdigest()


def _generated_item_fingerprint(item):
    return _draft_fingerprint(item["question"], item["answer"], item["kind"])


_BATCH_DRAFT_SALT = "accounts.generated-question.draft"


def _source_for_generated_item(item, chunks):
    """Attach a matching lecture chunk, not a guessed quotation."""
    hint = item.get("source_hint") or item["answer"]
    parts = [_term_key(part) for part in re.split(r";", hint)]
    parts = [part for part in parts if part]
    if not parts:
        return ""
    for chunk in chunks:
        text = " " + _term_key(chunk) + " "
        if all(f" {part} " in text for part in parts):
            return chunk
    # Some rule-based statements paraphrase the source. Keep the lecture
    # association, but do not present an unrelated chunk as their evidence.
    return ""


@login_required(login_url="teacher_login")
@require_POST
def save_generated_drafts(request, material_id):
    if get_user_role(request.user) != "teacher":
        return HttpResponseForbidden("Teachers only.")
    material = get_object_or_404(CourseMaterial, pk=material_id, teacher=request.user)
    generation_url = reverse("generate_questions", args=[material.pk]) + "#results-title"
    tokens = request.POST.getlist("draft_tokens")
    if not 1 <= len(tokens) <= 60:
        messages.error(request, "Select at least one generated question to save.")
        return redirect(generation_url)
    items = []
    for token in tokens:
        try:
            teacher_id, lecture_id, item = signing.loads(token, salt=_BATCH_DRAFT_SALT, max_age=3600)
        except signing.BadSignature:
            messages.error(request, "These results expired or could not be verified. Generate them again.")
            return redirect(generation_url)
        if (teacher_id, lecture_id) != (request.user.pk, material.pk):
            return HttpResponseForbidden("These drafts do not belong to this lecture.")
        items.append(item)
    created = 0
    with transaction.atomic():
        for item in items:
            _, added = SavedQuestionDraft.objects.get_or_create(
                material=material,
                fingerprint=_generated_item_fingerprint(item),
                defaults={
                    "kind": item["kind"], "question": item["question"], "answer": item["answer"],
                    "options": item.get("options", []), "correction": item.get("correction", ""),
                    "source_excerpt": item.get("source_excerpt", ""),
                },
            )
            created += added
    messages.success(request, f"Saved {created} draft(s). Already saved: {len(items) - created}.")
    return redirect("review_questions", material.pk)


class DraftEditForm(forms.Form):
    question = forms.CharField(max_length=2000)
    answer = forms.CharField(max_length=8000)
    correction = forms.CharField(max_length=8000, required=False)

    def __init__(self, *args, kind, **kwargs):
        super().__init__(*args, **kwargs)
        self.kind = kind
        if kind == SavedQuestionDraft.Kind.MCQ:
            for letter in "ABCD":
                self.fields[f"option_{letter}"] = forms.CharField(max_length=2000)

    def clean(self):
        data = super().clean()
        if self.kind == SavedQuestionDraft.Kind.MCQ:
            options = [data.get(f"option_{letter}", "") for letter in "ABCD"]
            key = data.get("answer", "")
            if not all(options) or len({normalize_source_text(o) for o in options}) != 4 or key not in tuple("ABCD"):
                raise forms.ValidationError("Enter four different options and select the correct letter.")
            data["answer"] = options["ABCD".index(key)]
            data["options"] = options
        elif self.kind == SavedQuestionDraft.Kind.TRUE_FALSE and data.get("answer") not in {"True", "False"}:
            raise forms.ValidationError("Select True or False.")
        return data


class ManualDraftForm(DraftEditForm):
    def __init__(self, *args, kind, **kwargs):
        super().__init__(*args, kind=kind, **kwargs)
        self.fields["question"].widget = forms.Textarea(attrs={"rows": 2})
        if kind == SavedQuestionDraft.Kind.MCQ:
            self.fields["answer"] = forms.ChoiceField(
                label="Correct option", choices=[("", "Choose the correct option"), *((letter, letter) for letter in "ABCD")],
            )
            self.fields.pop("correction")
            self.order_fields(["question", *[f"option_{letter}" for letter in "ABCD"], "answer"])
        elif kind == SavedQuestionDraft.Kind.TRUE_FALSE:
            self.fields["answer"] = forms.ChoiceField(
                choices=[("", "Choose the correct answer"), ("True", "True"), ("False", "False")],
            )
            self.fields["correction"].label = "Correction (optional, for a false statement)"
        else:
            self.fields["answer"].widget = forms.Textarea(attrs={"rows": 3})
            self.fields.pop("correction")


class ExamPrintForm(forms.ModelForm):
    duration_minutes = forms.IntegerField(min_value=1, max_value=600, label="Duration (minutes)")
    total_marks = forms.DecimalField(min_value=Decimal("0.01"), max_digits=6, decimal_places=2)

    class Meta:
        model = ExamPrintSettings
        fields = ["institution", "department", "subject", "instructor", "exam_date", "duration_minutes", "total_marks"]
        labels = {"institution": "University", "subject": "Official subject name", "instructor": "Instructor name"}
        widgets = {"exam_date": forms.DateInput(format="%Y-%m-%d", attrs={"type": "date"})}


class ExamMarksForm(forms.Form):
    def __init__(self, *args, approved, **kwargs):
        super().__init__(*args, **kwargs)
        self.approved = approved
        for question in approved:
            self.fields[f"marks_{question.pk}"] = forms.DecimalField(
                required=False, min_value=Decimal("0.01"), max_digits=6, decimal_places=2,
                initial=question.exam_marks, label=f"Marks for question: {question.question}",
                widget=forms.NumberInput(attrs={"step": "0.01", "inputmode": "decimal"}),
            )

    def clean(self):
        data = super().clean()
        submitted = {key for key in self.data if key.startswith("marks_")}
        if submitted != set(self.fields):
            raise forms.ValidationError("The approved set changed. Refresh the page and try again.")
        return data


def _approved_questions(material):
    return material.saved_question_drafts.filter(status=SavedQuestionDraft.Status.APPROVED).order_by("pk")


def _render_question_review(request, material, *, exam_form=None, marks_form=None):
    exam_settings = ExamPrintSettings.objects.filter(material=material).first()
    if exam_form is None:
        exam_form = ExamPrintForm(
            instance=exam_settings,
            initial={"instructor": request.user.get_full_name()} if not exam_settings else None,
        )
    approved = list(_approved_questions(material))
    if marks_form is None:
        marks_form = ExamMarksForm(approved=approved)
    groups = []
    number = 0
    grouped = exam_question_groups(approved, include_empty=True)
    for (kind, _), (title, questions, subtotal) in zip(EXAM_QUESTION_SECTIONS, grouped, strict=True):
        entries = []
        for question in questions:
            number += 1
            field_name = f"marks_{question.pk}"
            if field_name in marks_form.fields:
                entries.append((number, question, marks_form[field_name]))
        groups.append((kind, title, entries, format_marks(subtotal)))
    assigned = sum((q.exam_marks or Decimal("0") for q in approved), Decimal("0"))
    difference = exam_settings.total_marks - assigned if exam_settings else Decimal("0")
    issue = exam_marks_issue(approved, exam_settings.total_marks) if approved and exam_settings else ""
    return render(request, "review_questions.html", {
        "material": material, "drafts": material.saved_question_drafts.all(),
        "practice_students": material.practice_students.order_by("username"),
        "approved_count": len(approved),
        "exam_settings": exam_settings, "exam_form": exam_form,
        "marks_form": marks_form, "marks_groups": groups, "marks_issue": issue,
        "assigned_marks": format_marks(assigned),
        "remaining_marks": format_marks(difference) if difference > 0 else "",
        "excess_marks": format_marks(-difference) if difference < 0 else "",
    })


@login_required(login_url="teacher_login")
@require_safe
def review_questions(request, material_id):
    if get_user_role(request.user) != "teacher":
        return HttpResponseForbidden("Teachers only.")
    material = get_object_or_404(CourseMaterial, pk=material_id, teacher=request.user)
    return _render_question_review(request, material)


@login_required(login_url="teacher_login")
@require_POST
def update_practice_access(request, material_id):
    if get_user_role(request.user) != "teacher":
        return HttpResponseForbidden("Teachers only.")
    material = get_object_or_404(CourseMaterial, pk=material_id, teacher=request.user)
    target = reverse("review_questions", args=[material.pk]) + "#practice-access"
    action = request.POST.get("action")
    if action == "add":
        username = request.POST.get("username", "").strip()
        student = get_user_model().objects.filter(username=username, is_active=True, profile__role="student").first()
        if student is None:
            messages.error(request, "Enter the exact username of an active student account.")
        else:
            material.practice_students.add(student)
            messages.success(request, f"Practice access granted to {student.username}. Only shared questions are visible.")
    elif action == "remove":
        try:
            student_id = int(request.POST.get("student_id", ""))
        except (ValueError, TypeError):
            return HttpResponseBadRequest("Choose an assigned student.")
        member = get_object_or_404(material.practice_students, pk=student_id)
        material.practice_students.remove(member)
        messages.success(request, f"Practice access removed for {member.username}.")
    else:
        return HttpResponseBadRequest("Choose an access action.")
    return redirect(target)


@login_required(login_url="teacher_login")
@require_POST
def save_exam_print_settings(request, material_id):
    if get_user_role(request.user) != "teacher":
        return HttpResponseForbidden("Teachers only.")
    material = get_object_or_404(CourseMaterial, pk=material_id, teacher=request.user)
    form = ExamPrintForm(request.POST)
    if not form.is_valid():
        return _render_question_review(request, material, exam_form=form)
    ExamPrintSettings.objects.update_or_create(material=material, defaults=form.cleaned_data)
    messages.success(request, "Exam details saved. Both Word copies will use these details.")
    return redirect(reverse("review_questions", args=[material.pk]) + "#review-export")


@login_required(login_url="teacher_login")
@require_POST
def save_exam_marks(request, material_id):
    if get_user_role(request.user) != "teacher":
        return HttpResponseForbidden("Teachers only.")
    material = get_object_or_404(CourseMaterial, pk=material_id, teacher=request.user)
    settings = ExamPrintSettings.objects.filter(material=material).first()
    target = reverse("review_questions", args=[material.pk]) + "#marks-allocation"
    if not settings:
        messages.error(request, "Save the exam details first.")
        return redirect(reverse("review_questions", args=[material.pk]) + "#review-export")
    with transaction.atomic():
        approved = list(_approved_questions(material).select_for_update())
        if not approved:
            messages.error(request, "Approve at least one question before assigning marks.")
            return redirect(target)
        form = ExamMarksForm(request.POST, approved=approved)
        if not form.is_valid():
            return _render_question_review(request, material, marks_form=form)
        for question in approved:
            question.exam_marks = form.cleaned_data[f"marks_{question.pk}"]
        SavedQuestionDraft.objects.bulk_update(approved, ["exam_marks"])
    issue = exam_marks_issue(approved, settings.total_marks)
    if issue:
        messages.info(request, "Marks saved. " + issue)
    else:
        messages.success(request, "Marks saved. The total matches the exam details.")
    return redirect(target)


@login_required(login_url="teacher_login")
@require_safe
@never_cache
def export_review_docx(request, material_id, version):
    if get_user_role(request.user) != "teacher":
        return HttpResponseForbidden("Teachers only.")
    material = get_object_or_404(CourseMaterial, pk=material_id, teacher=request.user)
    if version not in {"questions", "answer-key"}:
        raise Http404
    approved = list(_approved_questions(material))
    if not approved:
        messages.info(request, "Approve at least one question before exporting.")
        return redirect("review_questions", material.pk)
    exam_settings = ExamPrintSettings.objects.filter(material=material).first()
    if not exam_settings:
        messages.info(request, "Save the exam details before downloading the Word files.")
        return redirect(reverse("review_questions", args=[material.pk]) + "#review-export")
    issue = exam_marks_issue(approved, exam_settings.total_marks)
    if issue:
        messages.error(request, issue)
        return redirect(reverse("review_questions", args=[material.pk]) + "#marks-allocation")
    download = build_review_docx(material, approved, exam_settings, include_answers=(version == "answer-key"))
    suffix = "teacher-copy-with-answers" if version == "answer-key" else "student-copy-questions-only"
    filename = (slugify(exam_settings.subject, allow_unicode=True)[:80] or f"exam-{material.pk}") + f"-{suffix}.docx"
    return FileResponse(
        download, as_attachment=True, filename=filename,
        content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


@login_required(login_url="teacher_login")
@require_http_methods(["GET", "HEAD", "POST"])
def add_manual_question(request, material_id, kind):
    if get_user_role(request.user) != "teacher":
        return HttpResponseForbidden("Teachers only.")
    material = get_object_or_404(CourseMaterial, pk=material_id, teacher=request.user)
    section_title = dict(EXAM_QUESTION_SECTIONS).get(kind)
    if section_title is None:
        raise Http404
    form = ManualDraftForm(request.POST if request.method == "POST" else None, kind=kind)
    if request.method == "POST" and form.is_valid():
        data = form.cleaned_data
        draft, created = SavedQuestionDraft.objects.get_or_create(
            material=material, fingerprint=_draft_fingerprint(data["question"], data["answer"], kind),
            defaults={
                "kind": kind, "question": data["question"], "answer": data["answer"],
                "options": data.get("options", []),
                "correction": data.get("correction", "") if kind == "true_false" and data["answer"] == "False" else "",
            },
        )
        if created:
            messages.success(request, "Draft saved. Approve it to add a marks field.")
        else:
            messages.info(request, "This question and answer are already saved for this lecture.")
        return redirect(reverse("review_questions", args=[material.pk]) + f"#draft-{draft.pk}")
    return render(request, "add_manual_question.html", {"material": material, "section_title": section_title, "form": form})


@login_required(login_url="teacher_login")
@require_POST
def review_question(request, material_id, draft_id):
    if get_user_role(request.user) != "teacher":
        return HttpResponseForbidden("Teachers only.")
    draft = get_object_or_404(
        SavedQuestionDraft, pk=draft_id, material_id=material_id, material__teacher=request.user
    )
    review_url = reverse("review_questions", args=[material_id]) + f"#draft-{draft.pk}"
    action = request.POST.get("action")
    if action == "edit":
        form = DraftEditForm(request.POST, kind=draft.kind)
        if not form.is_valid():
            errors = form.non_field_errors()
            messages.error(request, errors[0] if errors else "Enter a question (up to 2,000 characters) and an answer (up to 8,000).")
            return redirect(review_url)
        question, answer = form.cleaned_data["question"], form.cleaned_data["answer"]
        options = form.cleaned_data.get("options", [])
        correction = (
            form.cleaned_data["correction"]
            if draft.kind == SavedQuestionDraft.Kind.TRUE_FALSE and answer == "False" else ""
        )
        if (question, answer, options, correction) == (draft.question, draft.answer, draft.options, draft.correction):
            messages.info(request, "No changes to save.")
            return redirect(review_url)
        try:
            with transaction.atomic():
                SavedQuestionDraft.objects.filter(pk=draft.pk).update(
                    question=question, answer=answer,
                    fingerprint=_draft_fingerprint(question, answer, draft.kind),
                    options=options, correction=correction, exam_marks=None,
                    status=SavedQuestionDraft.Status.DRAFT, shared_for_practice=False,
                )
        except IntegrityError:
            messages.error(request, "This question and answer are already saved for this lecture.")
        else:
            messages.success(request, "Changes saved. Review the updated draft before approving it.")
    elif action in {"share_practice", "unshare_practice"}:
        share = action == "share_practice"
        target = SavedQuestionDraft.objects.filter(pk=draft.pk)
        if share:
            target = target.filter(
                status=SavedQuestionDraft.Status.APPROVED, question=draft.question,
                answer=draft.answer, options=draft.options, correction=draft.correction,
            )
        if target.update(shared_for_practice=share):
            messages.success(request, "Question shared for student practice." if share else "Question removed from student practice.")
        else:
            messages.error(request, "Only current approved questions can be shared for practice.")
    elif action in {"approve", "exclude", "restore"}:
        new_status = {
            "approve": SavedQuestionDraft.Status.APPROVED,
            "exclude": SavedQuestionDraft.Status.EXCLUDED,
            "restore": SavedQuestionDraft.Status.DRAFT,
        }[action]
        if action == "approve":
            changed = SavedQuestionDraft.objects.filter(
                pk=draft.pk, status=SavedQuestionDraft.Status.DRAFT,
                question=draft.question, answer=draft.answer, options=draft.options, correction=draft.correction,
            ).update(status=new_status, shared_for_practice=False)
            if not changed:
                messages.error(request, "Only a current draft can be approved. Check the question and try again.")
                return redirect(review_url)
        else:
            SavedQuestionDraft.objects.filter(pk=draft.pk).update(status=new_status, shared_for_practice=False)
        messages.success(request, {
            "approve": "Question approved.",
            "exclude": "Question excluded. Its text and source are still saved.",
            "restore": "Question returned to draft.",
        }[action])
    else:
        messages.error(request, "Choose a review action.")
    return redirect(review_url)


# ---------------------------------
# Generate Questions Using RAG + AI
# MCQ, True/False, Essay
# ---------------------------------
@login_required(login_url="teacher_login")
def generate_questions(request, material_id):
    if get_user_role(request.user) != "teacher":
        return HttpResponseForbidden("Teachers only.")

    material = get_object_or_404(
        CourseMaterial,
        id=material_id,
        teacher=request.user
    )

    context = {
        "material": material,
        "message": "",
        "generated_question": "",
        "source_filename": Path(material.file.name).name if material.file else ""
    }

    if request.method != "POST":
        return render(request, "generate_questions.html", context)

    # Read and validate requested question counts.
    try:
        mcq_count = int(request.POST.get("mcq_count") or 0)
        tf_count = int(request.POST.get("tf_count") or 0)
        essay_count = int(request.POST.get("essay_count") or 0)
    except (ValueError, TypeError):
        context["message"] = "Please enter valid question numbers."
        return render(request, "generate_questions.html", context)

    counts = [mcq_count, tf_count, essay_count]
    if any(count < 0 or count > 20 for count in counts):
        context["message"] = "Each question count must be between 0 and 20."
        return render(request, "generate_questions.html", context)

    if sum(counts) == 0:
        context["message"] = "Please select at least one question."
        return render(request, "generate_questions.html", context)

    try:
        # IMPORTANT: Re-read the exact file attached to this CourseMaterial.
        # This prevents generation from relying on old/stale ChromaDB chunks.
        if not material.file:
            raise ValueError("This course material has no attached file.")

        file_result = read_course_file(material.file.path)
        source_text = file_result.get("text", "")
        if not source_text.strip():
            raise ValueError("No readable text was extracted from this course material.")

        source_chunks = split_text_into_chunks(source_text)
        if not source_chunks:
            raise ValueError("The selected file did not produce any text chunks.")

        # Rebuild only this material's ChromaDB entries from its own file.
        # save_chunks is expected to replace the previous chunks for this material.
        saved_count = save_chunks(material, source_chunks)
        if not saved_count:
            raise ValueError("The selected material's chunks could not be saved to ChromaDB.")

        # Use distinct retrieval requests, while checking every returned chunk
        # against the freshly extracted source file for this material.
        question_types = [
            (
                "mcq",
                mcq_count,
                "MULTIPLE CHOICE QUESTIONS",
                "Important concepts, definitions, facts, methods, and comparisons."
            ),
            (
                "true_false",
                tf_count,
                "TRUE / FALSE QUESTIONS",
                "Factual statements, definitions, properties, and relationships."
            ),
            (
                "essay",
                essay_count,
                "SHORT-ANSWER QUESTIONS",
                "Main topics, explanations, processes, causes, effects, and comparisons."
            )
        ]

        source_chunk_keys = {
            normalize_source_text(chunk)
            for chunk in source_chunks
            if normalize_source_text(chunk)
        }

        generated_sections = []
        generation_errors = []
        evidence_by_kind = {}

        for question_type, count, title, retrieval_query in question_types:
            if count == 0:
                continue

            retrieved_chunks = search_chunks(
                material,
                retrieval_query,
                n_results=10
            )

            # Keep only exact chunks that exist in the freshly read selected file.
            verified_chunks = []
            seen_chunks = set()
            for chunk in retrieved_chunks or []:
                chunk_key = normalize_source_text(chunk)
                if chunk_key in source_chunk_keys and chunk_key not in seen_chunks:
                    verified_chunks.append(chunk)
                    seen_chunks.add(chunk_key)

            # Safe fallback: use this file's own chunks, never chunks from another
            # material, if semantic retrieval returns nothing usable.
            if not verified_chunks:
                verified_chunks = source_chunks[:min(len(source_chunks), 10)]

            evidence_by_kind[question_type] = "\n\n".join(verified_chunks)

        requested = {kind: count for kind, count, _, _ in question_types}
        saved_fingerprints = set(
            SavedQuestionDraft.objects.filter(material=material).values_list("fingerprint", flat=True)
        )
        matched_fingerprints = set()

        def is_previously_saved(item):
            fingerprint = _generated_item_fingerprint(item)
            if fingerprint not in saved_fingerprints:
                return False
            matched_fingerprints.add(fingerprint)
            return True

        drafts, items_by_kind = make_assessment_drafts(
            source_text, requested, evidence_by_kind, include_items=True,
            is_previously_saved=is_previously_saved if saved_fingerprints else None,
        )
        context["previously_saved_count"] = len(matched_fingerprints)
        context["new_draft_count"] = sum(map(len, items_by_kind.values()))
        groups = []
        for kind, count, title, _ in question_types:
            if not count:
                continue
            items = items_by_kind[kind]
            for item in items:
                item["source_excerpt"] = _source_for_generated_item(item, source_chunks)
                item["save_token"] = signing.dumps(
                    [request.user.pk, material.pk, item.copy()],
                    salt=_BATCH_DRAFT_SALT, compress=True,
                )
            groups.append({"title": title, "items": items, "wanted": count})
        context["draft_groups"] = groups
        context["has_draft_items"] = any(group["items"] for group in groups)
        for question_type, count, title, _ in question_types:
            if not count:
                continue
            result = drafts[question_type]
            generated_sections.append(f"{title}\n\n{result}")

            if "Generation failed" in result or "Generation incomplete" in result:
                generation_errors.append(title)

        context["generated_question"] = (
            "\n\n" + "=" * 50 + "\n\n"
        ).join(generated_sections)

        if generation_errors:
            context["message"] = (
                "There were not enough new, distinct questions to fill every requested count. "
                "Previously saved matches are not counted as new."
            )
        else:
            context["message"] = (
                f"Questions generated from {context['source_filename']} "
                "using its refreshed lecture content. "
                "Please review their accuracy before using them."
            )

        # Keep these values available to the template if it displays processing info.
        context["saved_count"] = saved_count

    except Exception as error:
        context["message"] = (
            f"Question generation failed: {type(error).__name__}: {error}"
        )

    return render(request, "generate_questions.html", context)
