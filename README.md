# Smart Exam System

A University of Anbar graduation project prototype. The instructor can extract readable text from PDF, DOCX and PPTX course material, search relevant passages, generate draft questions, review them, assign marks and export a printable exam and answer key. Students can access shared chapter practice, receive feedback and open a PDF practice summary.

This copy contains source code, migrations and tests only. It excludes course files, the live database, credentials, model caches and vector indexes. Formal online exams are not implemented. Class-code enrollment and exams combining multiple lecture files are proposals.

## Run locally

Use Python 3.13 in a fresh virtual environment. Run:

    python -m pip install -r requirements.txt
    python manage.py migrate
    python manage.py createsuperuser
    python manage.py runserver

Use the Django admin to create demonstration accounts as required by the role rules in accounts/views.py. Do not enter real student data for a demo. Semantic search may download model weights the first time it runs. Set a unique DJANGO_SECRET_KEY before using the project beyond a local demo.

## Test

    python manage.py test accounts
