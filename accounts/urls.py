
from django.urls import path
from django.views.generic import RedirectView
from . import views

urlpatterns = [

    # Home Page
    path(
        '',
        RedirectView.as_view(
            pattern_name='teacher_login',
            permanent=False
        ),
        name='home'
    ),

    # Teacher Login
    path('teacher-login/', views.teacher_login, name='teacher_login'),

    # Teacher Dashboard
    path('teacher-dashboard/', views.teacher_dashboard, name='teacher_dashboard'),

    # Student Login
    path('student-login/', views.student_login, name='student_login'),

    # Student Dashboard
    path('student-dashboard/', views.student_dashboard, name='student_dashboard'),
    path('student-logout/', views.student_logout, name='student_logout'),
    path('student-results/latest/', views.latest_student_practice_result, name='latest_student_practice_result'),
    path('student-practice/<int:material_id>/', views.student_practice, name='student_practice'),
    path('student-practice/<int:material_id>/results/<slug:token>/pdf/', views.download_student_practice_result, name='download_student_practice_result'),

    path("teacher-subjects/", views.teacher_subjects, name="teacher_subjects"),
    path("teacher-subjects/<int:subject_id>/", views.teacher_subject, name="teacher_subject"),
    path("teacher-subjects/<int:subject_id>/search/save/<int:material_id>/",
         views.save_search_draft, name="save_subject_search_draft"),
    path("teacher-subjects/<int:subject_id>/upload/", views.upload_material, name="upload_subject_material"),

    path("teacher-subjects/<int:subject_id>/question/<int:draft_id>/", views.review_question, name="review_subject_question"),
    path("teacher-subjects/<int:subject_id>/exam/<str:action>/", views.subject_exam_setup, name="subject_exam_setup"),
    path("teacher-subjects/<int:subject_id>/word/<str:version>/", views.subject_exam_export, name="subject_exam_export"),
    path("teacher-subjects/<int:subject_id>/submissions/", views.subject_exam_submissions, name="subject_exam_submissions"),
    path("student-exam/", views.student_class_exam, name="student_class_exam"),
    path("student-exam/result/<int:attempt_id>/pdf/", views.student_class_exam_pdf, name="student_class_exam_pdf"),

    # Upload Material
    path('upload-material/', views.upload_material, name='upload_material'),
    path('course-material/<int:material_id>/delete/', views.delete_course_material, name='delete_course_material'),

    # Process Material
    path('process-material/<int:material_id>/', views.process_material, name='process_material'),

    # Semantic Search
    path('semantic-search/<int:material_id>/', views.semantic_search, name='semantic_search'),

    path('semantic-search/<int:material_id>/save-draft/', views.save_search_draft, name='save_search_draft'),
    path('review-questions/<int:material_id>/', views.review_questions, name='review_questions'),
    path('review-questions/<int:material_id>/exam-details/', views.save_exam_print_settings, name='save_exam_print_settings'),
    path('review-questions/<int:material_id>/practice-access/', views.update_practice_access, name='update_practice_access'),
    path('review-questions/<int:material_id>/marks/', views.save_exam_marks, name='save_exam_marks'),
    path('review-questions/<int:material_id>/add/<str:kind>/', views.add_manual_question, name='add_manual_question'),
    path('review-questions/<int:material_id>/export/<str:version>/', views.export_review_docx, name='export_review_docx'),
    path('review-questions/<int:material_id>/<int:draft_id>/', views.review_question, name='review_question'),
    path('generate-questions/<int:material_id>/save-drafts/', views.save_generated_drafts, name='save_generated_drafts'),
    # Generate Questions
    path('generate-questions/<int:material_id>/', views.generate_questions, name='generate_questions'),
]
