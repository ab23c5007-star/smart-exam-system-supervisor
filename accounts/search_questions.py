"""Make short question drafts from the chapter chunks returned by teacher search."""
import itertools
import re

from nltk.stem import PorterStemmer

from .question_generator import _exact_source_facts, _term_key
from .question_quality import _make_bank

_STEM = PorterStemmer()
_STOP = set("""a an the is are was were be being do does did can could should would will
               of on in at for to from with and or vs versus than that this it its
               what which how why where when who about tell me explain define describe
               difference differences compare comparison between stand stands meaning
               give please lecture chapter question topic notes""".split())
_COMPARE = re.compile(r"\b(?:compar\w*|differ\w*|versus|vs)\b", re.I)
_SLIDE_HEADER = re.compile(r"\bIntroduction to Information Retrieval(?:\s+Sec\.\s*\d+(?:\.\d+)*)?", re.I)


def _search_terms(value):
    return {stem for word in _term_key(value).split() if word not in _STOP
            if (stem := _STEM.stem(word))}


def _draft_source(text):
    # Search results can have flattened PDF line breaks. Restore bullet boundaries
    # and remove the repeated slide footer only from the working copy.
    text = _SLIDE_HEADER.sub("\n", text)
    text = re.sub(r"(?<!^)([▪•●◦‣])", r"\n\1", text)
    return re.sub(r"(?<=[.!?])\s+(?=[A-Z][A-Za-z]+\s)", "\n", text)


def _copied_answer(answer, source):
    value = _term_key(answer)
    return bool(value) and f" {value} " in f" {_term_key(source)} "


def _comparison(source, terms):
    matches = []
    for label, answer, _, _ in _exact_source_facts(source):
        words = _search_terms(label)
        if words and words <= terms and _copied_answer(answer, source):
            matches.append((label, answer, words))
    for a, b in itertools.combinations(matches, 2):
        if a[2] - b[2] and b[2] - a[2] and len(a[2] | b[2]) >= len(terms) * .8:
            return {
                "question": f"How do {a[0]} and {b[0]} differ?",
                "answer": f"{a[0]}: {a[1]}.\n{b[0]}: {b[1]}.",
            }
    return None


def make_search_cards(query, chunks):
    """Return one relevant, source-supported short draft per matching chunk."""
    terms = _search_terms(query)
    compare = bool(_COMPARE.search(query))
    seen = set()
    cards = []
    for raw in chunks:
        source = _draft_source(raw)
        draft = None
        if terms and compare:
            draft = _comparison(source, terms)
        elif terms:
            candidates = []
            for _, question, answer in _make_bank(source)["essay"]:
                question_terms = _search_terms(question)
                hit = terms & (question_terms | _search_terms(answer))
                if not (terms & question_terms) or len(hit) < len(terms) * .6:
                    continue
                if _copied_answer(answer, source):
                    candidates.append(((len(hit), len(terms & question_terms)), question, answer))
            if candidates:
                _, question, answer = max(candidates, key=lambda item: item[0])
                draft = {"question": question, "answer": answer.rstrip(".") + "."}
        if draft:
            key = (_term_key(draft["question"]), _term_key(draft["answer"]))
            if key in seen:
                draft = None
            else:
                seen.add(key)
        cards.append({"text": raw, "draft": draft})
    return cards
