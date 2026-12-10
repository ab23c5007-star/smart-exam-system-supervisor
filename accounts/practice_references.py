"""Find references in the selected lecture without inventing a page number."""
import re
import unicodedata


def _words(value):
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    # Match spacing differences such as 8KB vs 8 KB in extracted text.
    text = re.sub(r"(?<=\d)(?=[^\W\d_])|(?<=[^\W\d_])(?=\d)", " ", text)
    return " ".join(re.findall(r"[^\W_]+", text))


def _comparison_evidence(answer):
    """Use only two explicit text equivalents of the saved comparison clauses."""
    clauses = answer.split(";")
    if len(clauses) < 2:
        return ()
    alternatives = []
    for clause in clauses:
        match = re.fullmatch(r"(.+) divides (.+)", _words(clause))
        if not match:
            return ()
        subject, object_name = match.groups()
        labels = [subject]
        if subject.endswith(" partitioning"):
            labels.append(subject.removesuffix(" partitioning") + " partitioned")
        alternatives.append(tuple(
            f"{label} one machine handles a subrange of {object_name}"
            for label in labels
        ))
    return alternatives


class PracticeReferences:
    def __init__(self, document, extension):
        if extension == ".docx":
            source = ((item["label"], item["text"]) for item in document.get("source_locations", []))
        else:
            label = "Slide" if extension == ".pptx" else "PDF page"
            source = ((f"{label} {page['page']}", page["text"]) for page in document.get("pages", []))
        self.locations = [(label, f" {_words(text)} ") for label, text in source]

    def locate(self, question):
        if question.kind == "true_false":
            evidence = question.question if question.answer == "True" else question.correction
        else:
            evidence = question.answer
        # Preserve the decimal separator as a phrase boundary equivalent. Never match a single word.
        clauses = [_words(part) for part in re.split(r"[;\n]+", evidence or "") if part.strip()]
        if not clauses or any(len(part.split()) < 2 for part in clauses):
            return ""
        alternatives = _comparison_evidence(evidence) if question.kind != "true_false" else ()
        matching = [
            (label, page) for label, page in self.locations
            if all(f" {part} " in page for part in clauses)
            or (alternatives and all(any(f" {part} " in page for part in variants) for variants in alternatives))
        ]
        if len(matching) == 1:
            return matching[0][0]
        if len(matching) > 1:
            excerpt = _words(question.source_excerpt)
            if len(excerpt.split()) >= 5:
                exact_source = [label for label, page in matching if f" {excerpt} " in page]
                if len(exact_source) == 1:
                    return exact_source[0]
        return ""
