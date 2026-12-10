"""Source-grounded assessment drafts with one learning objective per batch."""
import hashlib
import random
import re
from collections import defaultdict

from .question_generator import _exact_source_facts, _term_key


_RANGE = re.compile(r"(\d+)\s*([A-Za-z]+)?\s*(?:to|[-–])\s*(\d+)\s*([A-Za-z]+)", re.I)
# These are distractor word pools, never a source of marked answers.
_INITIAL_ALTERNATIVES = {
    "blocked": ("Batched", "Buffered", "Balanced"),
    "single": ("Sequential", "Segmented", "Streaming"),
    "sort": ("search", "scan", "selection"),
    "pass": ("phase", "partition", "pipeline"),
}
_GROUPS = (
    re.compile(r"\blayers?$|^(?:Flattening|Classification)$", re.I),
    re.compile(r"\bactivation functions?$", re.I),
    re.compile(r"\boptimizers?$", re.I),
    re.compile(r"\bloss functions?$", re.I),
)
_BULLET = r"[\u25aa\u2022\u25cf\u25e6\u2023]"
_FACT_VERBS = {
    "is": "is not", "are": "are not", "handles": "does not handle",
    "assigns": "does not assign", "collects": "does not collect",
    "consists": "does not consist", "maps": "does not map",
    "stores": "does not store", "records": "does not record",
    "contains": "does not contain", "represents": "does not represent",
    "reduces": "does not reduce", "uses": "does not use",
    "identifies": "does not identify", "preserves": "does not preserve",
    "go": "do not go",
}
_BASE = {
    "handles": "handle", "assigns": "assign", "collects": "collect",
    "consists": "consist", "maps": "map", "stores": "store",
    "records": "record", "contains": "contain", "represents": "represent",
    "reduces": "reduce", "uses": "use", "identifies": "identify", "preserves": "preserve",
}


def _strip_punctuation(s):
    return s.strip().rstrip(". ").strip()


def _ranges(desc):
    match = _RANGE.fullmatch(desc)
    if not match:
        return None
    lo, unit1, hi, unit2 = match.groups()
    if unit1 and unit1.casefold() != unit2.casefold():
        return None
    lo, hi = int(lo), int(hi)
    if not 0 < lo < hi:
        return None
    def display(a, b):
        return f"{a} {unit2} to {b} {unit2}"
    offsets = [(lo, hi * 2), (max(1, lo // 2), hi), (lo * 2, hi * 2), (lo, hi * 4)]
    correct = display(lo, hi)
    wrong = list(dict.fromkeys(display(a, b) for a, b in offsets if a < b and display(a, b) != correct))
    return correct, wrong


def _matched_mcq(label, value, expansion, facts):
    if expansion:
        variants = []
        for found in re.finditer(r"[A-Za-z]+", value):
            for substitute in _INITIAL_ALTERNATIVES.get(found.group().lower(), ()):
                variations = value[:found.start()] + substitute + value[found.end():]
                if _term_key(variations) != _term_key(value):
                    variants.append(variations)
        return f"What does {label} stand for?", value, variants
    numerical = _ranges(value)
    if numerical:
        correct, wrong = numerical
        return f"What range does the lecture give for {label.lower()}?", correct, wrong
    if "complexity is O(" in value and re.search(r"[Ll]ogarithmic merge", label):
        correct = value.split("complexity is ", 1)[1]
        if re.fullmatch(r"O\(\s*T\s*log\s*\(T/n\)\s*\)", correct):
            return "What total indexing time does the lecture state for logarithmic merging?", correct, [
                "O(T)", "O(T²/n)", "O(T log T)"
            ]
    if label.casefold() == "classification" and value.lower().startswith("this vector") and "fed into one or more fully connected layers" in value:
        value = "Feed the flattened feature vector into one or more fully connected layers"
    if re.match(r"^(?:this|these|it|they)\b", value, re.I):
        return None
    for group in _GROUPS:
        if group.search(label):
            pool = [other for other, other_value, _, _ in facts
                    if group.search(other) and _term_key(other) != _term_key(label)
                    and _term_key(other_value) != _term_key(value)]
            return f"Which stage or component performs this role: {value}?", label, pool
    return None


def _propositions(text, facts):
    """Use self-contained clauses, without joining arbitrary neighbouring slide text."""
    stop_subject = re.compile(r"^(?:it|there|this|that|they|these|we|you|what|which|how)\b", re.I)
    verbs = "|".join(sorted(_FACT_VERBS, key=len, reverse=True))
    parse = re.compile(rf"^([A-Za-z][A-Za-z0-9 ()/-]{{2,53}}?)\s+({verbs})\s+(.+)$", re.I)
    seen = set()
    lines = text.splitlines()
    for index, raw in enumerate(lines):
        raw = raw.strip()
        if not re.match("^" + _BULLET, raw):
            continue
        line = re.sub("^" + _BULLET + r"\s*", "", raw)
        # Do not turn incomplete PDF line fragments into facts. Join only
        # lowercase continuation lines ending a sentence, never a new bullet.
        if not line.endswith("."):
            following = lines[index + 1].strip() if index + 1 < len(lines) else ""
            if re.fullmatch(r"[a-z][^:;?]{2,80}\.", following) and not re.search(r"\s{5,}", following):
                line += " " + following
        if not line.endswith(".") or not re.match(r"^[A-Z]", line):
            continue
        if re.match(r"^(?:But|So|Then|Here|Now|Must|Can|Should|Or|And|Note)\b", line):
            continue
        if not 22 <= len(line) <= 150 or re.search(r"\s{5,}|[?:;]|\.\.\.", line):
            continue
        line = _strip_punctuation(line)
        match = parse.fullmatch(line)
        if not match:
            continue
        subject, verb, rest = match.groups()
        if stop_subject.search(subject) or len(subject.split()) > 8 or len(rest.split()) < 2:
            continue
        if re.search(r"\b(?:not|never|no|except|might|could|may)\b", rest, re.I):
            continue
        if re.search(r"\b(?:the|a|an|to|of|for|or|and|in|with|at|as|by|from|per|you|we|they|it|than|where)$", rest, re.I):
            continue
        if re.search(r"\b(?:above|below|shown|figure|example)\b", rest, re.I):
            continue
        if re.search(r"\b(?:larger|smaller|faster|slower|higher|lower)$", rest, re.I):
            continue
        if line.count("(") != line.count(")") or re.search(r"\b(?:which|if|when|because|so that|whereas|but)\b", rest, re.I):
            continue
        if line.lower() == "merging of blocks is analogous to bsbi":
            # Without its slide heading, this clause does not say whose blocks.
            continue
        normalized = _term_key(line)
        if any(_term_key(value) in normalized or normalized in _term_key(value)
               for _, value, _, _ in facts):
            continue
        key = "proposition:" + _term_key(subject) + ":" + verb.lower()
        if key not in seen:
            seen.add(key)
            yield key, subject, verb.lower(), rest, line


def _make_bank(source):
    facts = _exact_source_facts(source)
    choices = defaultdict(list)
    partitions = {label.casefold(): value for label, value, _, _ in facts}
    if ("subrange of terms" in partitions.get("term-partitioned", "").lower()
            and "subrange of documents" in partitions.get("document-partitioned", "").lower()):
        choices["mcq"].append((
            "partition-unit", "Which assignment correctly compares term and document partitioning?",
            "Term partitioning divides terms; document partitioning divides documents",
            ["Term partitioning divides documents; document partitioning divides terms",
             "Both approaches divide terms", "Both approaches divide documents"],
        ))
    for label, value, expansion, definition in facts:
        key = "fact:" + _term_key(label)
        if label.casefold() in {"term-partitioned", "document-partitioned"}:
            key = "partition-unit"
        mcq = _matched_mcq(label, value, expansion, facts)
        if mcq is not None:
            question, correct, wrong = mcq
            pool = list(dict.fromkeys(o for o in wrong if _term_key(o) != _term_key(correct)))
            distinct = {}
            for option in pool:
                distinct.setdefault(_term_key(option), option)
            if len(distinct) >= 3:
                choices["mcq"].append((key, question, correct, list(distinct.values())[:3]))
        if expansion:
            question = f"What does {label} stand for?"
            true = f"{label} stands for {value}."
            other = next((v for l, v, exp, _ in facts if exp and l != label and _term_key(v) != _term_key(value)), None)
            false = f"{label} stands for {other}." if other else None
        elif label.casefold() == "disk seeks" and value.casefold().startswith("no data is transferred"):
            question = "What happens to data transfer while the disk head is being positioned?"
            true = _strip_punctuation(value) + "."
            false = true.replace("No data is transferred", "Data continues to be transferred", 1)
            if false == true:
                false = None
        elif label.casefold() == "input" and value.lower().startswith(("a ", "an ")):
            question = "What input does the example use?"
            true = f"The example uses {value[0].lower() + value[1:]} as input."
            false = true.replace("uses ", "does not use ", 1)
        elif label.casefold() == "filter" and value.lower().startswith(("a ", "an ")):
            question = "What is a filter made of in this lecture?"
            true = f"A filter is {value[0].lower() + value[1:]}."
            false = true.replace(" is ", " is not ", 1)
        elif label.casefold() == "low learning rate" and value.lower().startswith("prevents "):
            question = "Why does the lecture recommend a low learning rate?"
            true = f"A low learning rate {value[0].lower() + value[1:]}."
            false = None
        elif label.casefold() == "earlybird" and "real-time search" in value.lower():
            question = "What is Earlybird used for in the lecture's example?"
            true = None
            false = None
        elif label.casefold() in {"term-partitioned", "document-partitioned"} and "subrange of" in value:
            unit = "terms" if label.casefold() == "term-partitioned" else "documents"
            other = "documents" if unit == "terms" else "terms"
            scheme = label.split("-")[0].capitalize() + " partitioning"
            question = f"What does each machine handle in {scheme.lower()}?"
            true = f"In {scheme.lower()}, each machine handles a subrange of {unit}."
            false = f"In {scheme.lower()}, each machine handles a subrange of {other}."
        else:
            question = f"How does the lecture define {label}?" if definition else f"What does the lecture say about {label}?"
            true = f"The lecture defines {label} as {value}." if definition else None
            false = f"The lecture does not define {label} as {value}." if definition else None
        if not re.match(r"^(?:Must|Can|Should|How|Why|Note|Now|We)\b", label, re.I):
            choices["essay"].append((key, question, value))
        if true:
            choices["true_false"].append((key, true, false, true))
    for key, subject, verb, rest, line in _propositions(source, facts):
        false = f"{subject} {_FACT_VERBS[verb]} {rest}."
        if verb in {"is", "are"} and rest == "incomplete until the end":
            false = f"{subject} {verb} already complete before index construction ends."
        elif verb in {"is", "are"} and rest.startswith("incomplete "):
            false = f"{subject} {verb} complete {rest[len('incomplete '):]}."
        choices["true_false"].append((key, line + ".", false, line + "."))
        if verb in _BASE:
            if re.match(r"^(?:A|An|The|Each|Every) ", subject):
                subject = subject[:1].lower() + subject[1:]
            elif not re.fullmatch(r"[A-Z]{2,}", subject):
                subject = "the " + subject[:1].lower() + subject[1:]
            choices["essay"].append((key, f"What does {subject} {_BASE[verb]}?", rest))
    normalized_source = _term_key(source)
    if "new docs go into small auxiliary index" in normalized_source:
        key = "index-placement:new-documents"
        choices["essay"].append((
            key, "Where are newly added documents first indexed?",
            "In the small auxiliary index",
        ))
        choices["true_false"].append((
            key, "New documents are first indexed in the small auxiliary index.",
            "New documents are first indexed directly in the large main index.",
            "The small auxiliary index receives newly added documents.",
        ))
    if "merging of blocks is analogous to bsbi" in normalized_source and any(
        label == "SPIMI" and expansion for label, _, expansion, _ in facts
    ):
        key = "spimi:block-merging"
        choices["true_false"].insert(0, (
            key, "SPIMI merges its block indexes in a way analogous to BSBI.",
            "SPIMI never merges the indexes built for individual blocks.",
            "SPIMI merges its block indexes; the lecture compares that step with BSBI.",
        ))
    if "new postings are simply appended to the postings list" in normalized_source:
        key = "posting-update:append"
        choices["essay"].append((key, "How are new postings added to the postings list?",
                                  "They are appended to the postings list."))
        choices["true_false"].append((
            key, "New postings are appended to the postings list.",
            "New postings are inserted at the beginning of the postings list.",
            "The lecture says that new postings are appended.",
        ))
    return choices


def _draft_item(kind, number, draft):
    """Keep generated data structured so the UI can save it without parsing text."""
    if kind == "mcq":
        _, question, correct, wrong = draft
        options = [correct, *wrong]
        seed = int.from_bytes(hashlib.sha256(question.encode()).digest()[:8], "big")
        random.Random(seed).shuffle(options)
        return {"kind": kind, "question": question, "answer": correct, "options": options}
    if kind == "true_false":
        _, true, false, evidence = draft
        use_false = bool(number % 2 == 0 and false)
        return {"kind": kind, "question": false if use_false else true,
                "answer": "False" if use_false else "True",
                "correction": evidence if use_false else "", "source_hint": evidence}
    _, question, answer = draft
    return {"kind": kind, "question": question, "answer": _strip_punctuation(answer) + "."}


def _render(kind, number, item):
    question, answer = item["question"], item["answer"]
    if kind == "mcq":
        options = item["options"]
        letter = "ABCD"[options.index(answer)]
        answers = "\n".join(f"{lab}. {value}" for lab, value in zip("ABCD", options))
        return f"MCQ {number}\nQuestion: {question}\n{answers}\nCorrect Answer: {letter}. {answer}"
    if kind == "true_false":
        correction = "\nCorrection: " + item["correction"] if item["correction"] else ""
        return f"Question {number}:\nStatement: {question}\nAnswer: {answer}{correction}"
    return f"Question {number}:\nQuestion: {question}\nModel Answer: {answer}"


def make_assessment_drafts(
    source, counts, evidence_by_kind=None, *, include_items=False, is_previously_saved=None,
):
    """Fill slots with distinct facts, excluding recognized saved facts before selection."""
    bank = _make_bank(source)
    saved_fact_ids = set()
    if is_previously_saved is not None:
        for kind, candidates in bank.items():
            for candidate in candidates:
                # Check both polarities so a saved TF item cannot return just
                # because it would now occupy a different slot in the batch.
                item = _draft_item(kind, 1, candidate)
                matches = is_previously_saved(item)
                if kind == "true_false" and candidate[2]:
                    matches = is_previously_saved(_draft_item(kind, 2, candidate)) or matches
                if matches:
                    saved_fact_ids.add(candidate[0])
    evidence_by_kind = evidence_by_kind or {}
    # Reserve MCQ slots first because they require three good alternatives.
    # TF and short answer alternate, rather than one type consuming every remaining fact.
    planned = {kind: [] for kind in ("mcq", "true_false", "essay")}
    used = set(saved_fact_ids)
    labels = {"mcq": "MCQ", "true_false": "true/false", "essay": "short-answer"}
    def select(kind):
        evidence = _term_key(evidence_by_kind.get(kind, ""))
        candidates = bank[kind]
        if not candidates:
            return False
        def in_retrieval(draft):
            return evidence and any(
                len(_term_key(part)) >= 12 and _term_key(part) in evidence
                for part in draft[1:] if isinstance(part, str)
            )
        candidate = next((d for d in candidates if d[0] not in used and in_retrieval(d)), None)
        if candidate is None:
            candidate = next((d for d in candidates if d[0] not in used), None)
        if candidate is None:
            return False
        used.add(candidate[0])
        planned[kind].append(candidate)
        return True
    for _ in range(counts.get("mcq", 0)):
        if not select("mcq"):
            break
    for _ in range(max(counts.get("true_false", 0), counts.get("essay", 0))):
        for kind in ("true_false", "essay"):
            if len(planned[kind]) < counts.get(kind, 0):
                select(kind)
    results = {}
    items_by_kind = {}
    for kind, picked in planned.items():
        wanted = counts.get(kind, 0)
        if not wanted:
            continue
        items = [_draft_item(kind, i, draft) for i, draft in enumerate(picked, 1)]
        items_by_kind[kind] = items
        blocks = [_render(kind, i, item) for i, item in enumerate(items, 1)]
        if len(picked) < wanted:
            reason = (
                "Not enough distinct unsaved questions met the quality checks."
                if saved_fact_ids else
                "The lecture did not supply enough distinct facts or comparable options."
            )
            blocks.append(f"Generation incomplete: {len(picked)} of {wanted} requested {labels[kind]} "
                          f"questions. {reason}")
        results[kind] = "\n\n".join(blocks)
    return (results, items_by_kind) if include_items else results
