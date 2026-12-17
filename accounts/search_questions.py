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
               give please lecture chapter question topic notes full form expand expands expanded abbreviation""".split())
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
        if a[2] - b[2] and b[2] - a[2] and (a[2] | b[2]) == terms:
            return {
                "question": f"How do {a[0]} and {b[0]} differ?",
                "answer": f"{a[0]}: {a[1]}.\n{b[0]}: {b[1]}.",
            }
    return None


_INTENT = re.compile(r"^(why|when|where|how many|how much|how|who|what)\b", re.I)
_EXPANSION = re.compile(r"\b(?:stands? for|full form|expand(?:s|ed)?|abbreviation for)\b", re.I)
_DEFINITION = re.compile(r"^(?:what (?:is|are)\b|define\b)", re.I)
_ACRONYM_QUERY = re.compile(r"^[A-Z]{2,10}[?.]?$")


def _intent(value):
    if _EXPANSION.search(value):
        return "expansion"
    match = _INTENT.match(value.strip())
    return match.group(1).lower() if match else None


_EXPANSION_LABEL = re.compile(
    r"\b([A-Z]{2,10})\s*(?::|=|stands? for)\s*"
    r"([A-Za-z][A-Za-z \t\-\u2011]{2,85}?)\s*(?=$|[\n(.?!;\u25aa\u2022])"
)


def _literal_expansions(chunk, terms):
    for label, phrase in _EXPANSION_LABEL.findall(chunk):
        phrase = " ".join(phrase.split())
        words = re.findall(r"[A-Za-z]+", phrase)
        if _search_terms(label) == terms and "".join(word[0].upper() for word in words) == label:
            yield 4, f"What does {label} stand for?", phrase + "."


_ARTICLE_DEFINITION = re.compile(
    r"(?im)^[ \t]*(?:[-\u2022\u25aa][ \t]*)?(?:an?|the)[ \t]+"
    r"([a-z][a-z0-9 -]{1,65}?)(?:[ \t]+\([A-Z0-9]{2,10}\))?[ \t]+is[ \t]+"
    r"([^.!?\n]{8,240})\.(?=\s|$)"
)


def _literal_definitions(working, terms):
    for label, answer in _ARTICLE_DEFINITION.findall(working):
        if _search_terms(label) == terms and not re.match(r"(?:not|also|often|usually)\b", answer, re.I):
            yield 3, f"What is {label}?", answer.strip() + "."


def find_search_answer(query, chunks):
    """Choose one copied answer that satisfies the actual question, not only its topic."""
    terms = _search_terms(query)
    if not terms:
        return None
    intent = _intent(query)
    compare = bool(_COMPARE.search(query))
    acronym = _ACRONYM_QUERY.fullmatch(query.strip())
    best = None
    top_answers = set()
    for raw in chunks:
        working = _draft_source(raw)
        if compare:
            draft = _comparison(working, terms) if intent in (None, "what", "how") else None
            candidates = [(3, draft["question"], draft["answer"])] if draft else []
        else:
            candidates = list(_literal_expansions(raw, terms)) if (
                intent == "expansion" or acronym or _DEFINITION.match(query.strip())
            ) else []
            if _DEFINITION.match(query.strip()) and intent != "expansion":
                candidates.extend(_literal_definitions(working, terms))
            subjects = {frozenset(_search_terms(label)) for label, _, _, _ in _exact_source_facts(working)}
            for _, prompt, answer in _make_bank(working)["essay"]:
                prompt_terms = _search_terms(prompt)
                if not terms <= prompt_terms or not _copied_answer(answer, raw):
                    continue
                prompt_intent = _intent(prompt)
                if intent == "expansion" or acronym:
                    if prompt_intent != "expansion" or terms != prompt_terms:
                        continue
                elif prompt_intent == "expansion":
                    # "What is BSBI?" can be answered with its expansion,
                    # but not "How does BSBI work?" or "When was BSBI made?"
                    if not _DEFINITION.match(query.strip()) or terms != prompt_terms:
                        continue
                elif intent is not None and intent != prompt_intent:
                    continue
                # Require that the generated prompt adds no unasked substantive
                # topic, unless the query names exactly its source subject.
                exact = terms == prompt_terms
                if not exact and (frozenset(terms) not in subjects or (intent and not _DEFINITION.match(query.strip()))):
                    continue
                score = (2 if exact else 1)
                candidates.append((score, prompt, answer.rstrip(".") + "."))
        for score, prompt, answer in candidates:
            key = tuple(sorted(_term_key(line) for line in answer.splitlines()))
            if best is None or score > best[0]:
                best = (score, {"text": raw, "draft": {"question": query if (intent or compare) else prompt, "answer": answer}})
                top_answers = {key}
            elif score == best[0]:
                top_answers.add(key)
    return best[1] if best and len(top_answers) == 1 else None
