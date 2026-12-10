

import re

import random

import hashlib

from functools import lru_cache

from difflib import SequenceMatcher
from contextvars import ContextVar
from time import monotonic



import torch

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM





# ---------------------------------

# Local AI Model

# ---------------------------------



MODEL_NAME = "google/flan-t5-large"
_generation_deadline = ContextVar("question_generation_deadline", default=None)





@lru_cache(maxsize=1)

def get_generator():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)



    device = torch.device(

        "cuda" if torch.cuda.is_available() else "cpu"

    )



    model.to(device)

    model.eval()



    return tokenizer, model, device





# ---------------------------------

# Run AI Model

# ---------------------------------



def run_model(prompt, max_new_tokens=100, sampling=False):

    deadline = _generation_deadline.get()
    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError("Model generation reached its time budget.")
    tokenizer, model, device = get_generator()
    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError("Model startup used the remaining generation time.")



    inputs = tokenizer(

        prompt,

        return_tensors="pt",

        max_length=512,

        truncation=True

    )



    inputs = {

        key: value.to(device)

        for key, value in inputs.items()

    }



    generation_options = {

        "max_new_tokens": max_new_tokens,

        "no_repeat_ngram_size": 3,

        "repetition_penalty": 1.1,

        "pad_token_id": tokenizer.pad_token_id,

        "eos_token_id": tokenizer.eos_token_id

    }



    if sampling:

        generation_options.update({

            "do_sample": True,

            "temperature": 0.8,

            "top_p": 0.9

        })

    else:

        generation_options.update({

            "do_sample": False,

            "num_beams": 4,

            "early_stopping": True

        })



    if deadline is not None:
        generation_options["max_time"] = max(0.1, deadline - monotonic())
        # Greedy decoding costs less than beam search in the bounded fallback.
        if not sampling:
            generation_options["num_beams"] = 1
            generation_options.pop("early_stopping", None)
    with torch.inference_mode():

        outputs = model.generate(

            **inputs,

            **generation_options

        )



    return tokenizer.decode(

        outputs[0],

        skip_special_tokens=True

    ).strip()





# ---------------------------------

# Clean Output

# ---------------------------------



def clean_output(text):

    text = str(text or "").strip()



    lines = []

    for line in text.splitlines():

        line = re.sub(r"\s+", " ", line).strip()

        if line:

            lines.append(line)



    return "\n".join(lines)





def clean_single_line(text):

    return re.sub(r"\s+", " ", str(text or "")).strip()





# ---------------------------------

# Normalize Text

# ---------------------------------



def normalize(text):

    text = str(text or "").casefold()

    return re.sub(r"[^a-z0-9]+", "", text)





# Known acronym expansions.

# Add entries only when the expansion is confirmed by the lecture/source.

KNOWN_ACRONYM_EXPANSIONS = {

    "fedavg": ("FedAvg", "Federated Averaging"),

    "bsbi": ("BSBI", "Blocked Sort-Based Indexing"),

}





def get_known_acronym_expansion(passage, question):
    """Return a curated expansion only for an explicit acronym-definition question."""
    passage = str(passage or "")
    question = str(question or "")

    asks_for_expansion = re.search(
        r"\b(?:what\s+does|what\s+do|what\s+is\s+the\s+full\s+form\s+of|"
        r"expand|stands?\s+for|full\s+form\s+of|meaning\s+of)\b",
        question,
        flags=re.IGNORECASE,
    )
    if not asks_for_expansion:
        return ""

    for _key, (acronym, expansion) in KNOWN_ACRONYM_EXPANSIONS.items():
        acronym_pattern = rf"\b{re.escape(acronym)}\b"
        if (
            re.search(acronym_pattern, passage, flags=re.IGNORECASE)
            and re.search(acronym_pattern, question, flags=re.IGNORECASE)
        ):
            return expansion

    return ""


def extract_named_heading_fact(passage):
    """Extract a simple 'Name: description at Context' fact from lecture headings."""
    text = str(passage or "")
    pattern = re.compile(
        r"(?<![A-Za-z])"
        # Use the final capitalized word immediately before the colon. This
        # avoids accidentally treating preceding chapter/section headings as
        # part of the concept name (for example, "Information Retrieval Earlybird:").
        r"(?P<entity>[A-Z][A-Za-z0-9-]*)"
        r"\s*:\s*"
        r"(?P<fact>[A-Z][A-Za-z0-9-]*(?:\s+[A-Za-z][A-Za-z0-9-]*){1,5}?)"
        r"\s+at\s+"
        r"(?P<context>[A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*){0,2})"
        r"(?=\s*(?:[▪•\n.;]|$))"
    )
    match = pattern.search(text)
    if not match:
        return None

    entity = clean_single_line(match.group("entity"))
    fact = clean_single_line(match.group("fact"))
    context = clean_single_line(match.group("context"))

    if len(fact.split()) < 2:
        return None

    return {"entity": entity, "fact": fact, "context": context}


def heading_fact_question(passage):
    """Build a natural question from a clearly structured named heading."""
    fact = extract_named_heading_fact(passage)
    if not fact:
        return ""
    return f"What does {fact['entity']} provide at {fact['context']}?"


# ---------------------------------

# Remove Leading Label

# ---------------------------------



def remove_label(text, labels):

    labels = sorted(labels, key=len, reverse=True)



    label_pattern = "|".join(

        re.escape(label) for label in labels

    )



    pattern = (

        r"^\s*(?:"

        + label_pattern

        + r")\s*(?::|-)?\s*"

    )



    return re.sub(

        pattern,

        "",

        str(text or ""),

        count=1,

        flags=re.IGNORECASE

    ).strip()





# ---------------------------------

# Split Lecture

# ---------------------------------



def split_lecture(text):
    """Split lecture text into overlapping, sentence-aware passages."""
    text = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    # Preserve bullet boundaries even when PDF extraction places several
    # bullets on one physical line. This is important for complete list answers.
    units = []
    for raw_line in text.split("\n"):
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue

        bullet_parts = re.split(r"\s*[▪•●◦]\s*", line)
        for part_index, part in enumerate(bullet_parts):
            part = part.strip()
            if not part:
                continue
            sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", part)
            for sentence in sentences:
                sentence = sentence.strip(" \t-\u2013\u2014")
                if sentence:
                    # Keep a recognizable delimiter between extracted list items.
                    if part_index > 0:
                        sentence = "▪ " + sentence
                    units.append(sentence)

    if not units:
        return []

    chunk_size = 160
    overlap_words = 30
    passages = []
    current = []
    current_words = 0

    def flush_chunk(items):
        value = " ".join(items).strip()
        if value:
            passages.append(value)

    for unit in units:
        unit_words = unit.split()

        # A single very long sentence must be split to respect the model limit.
        if len(unit_words) > chunk_size:
            if current:
                flush_chunk(current)
                current = []
                current_words = 0
            for start in range(0, len(unit_words), chunk_size - overlap_words):
                piece = unit_words[start:start + chunk_size]
                if piece:
                    flush_chunk([" ".join(piece)])
                if start + chunk_size >= len(unit_words):
                    break
            continue

        if current and current_words + len(unit_words) > chunk_size:
            previous = current[:]
            flush_chunk(previous)

            # Carry complete trailing sentences up to the overlap target.
            carry = []
            carry_words = 0
            for sentence in reversed(previous):
                size = len(sentence.split())
                if carry and carry_words + size > overlap_words:
                    break
                if not carry and size > overlap_words:
                    break
                carry.insert(0, sentence)
                carry_words += size

            current = carry
            current_words = carry_words

        current.append(unit)
        current_words += len(unit_words)

    if current:
        flush_chunk(current)

    # Remove accidental duplicate chunks while preserving their order.
    unique = []
    seen = set()
    for passage in passages:
        key = normalize(passage)
        if key and key not in seen:
            seen.add(key)
            unique.append(passage)
    return unique


# ---------------------------------

# Reject Negative MCQ Questions

# ---------------------------------



def is_negative_question(question):

    return bool(

        re.search(

            r"\b(not|except|false|least|incorrect|wrong)\b",

            question,

            flags=re.IGNORECASE

        )

    )


def is_broad_list_question(question):
    """Reject questions that ask for a list but provide single-item choices."""
    question = str(question or "").strip()
    list_nouns = (
        r"requirements|features|steps|components|advantages|disadvantages|"
        r"characteristics|benefits|factors|limitations|properties|criteria|"
        r"functions|goals|objectives|methods|types|stages"
    )
    patterns = (
        rf"\bwhat\s+are\s+(?:(?:some|the|main|key|major|important|all)\s+)?(?:{list_nouns})\b",
        rf"\b(?:list|name|identify|mention|give)\s+(?:(?:all|the|main|key)\s+)?(?:{list_nouns})\b",
        r"\bwhat\s+are\s+(?:the\s+)?main\s+(?:points|items)\b",
    )
    return any(re.search(pattern, question, flags=re.IGNORECASE) for pattern in patterns)





# ---------------------------------

# Generate Question

# ---------------------------------



def _question_word_root(word):
    """Apply a small, conservative normalization for question grounding."""
    word = word.lower()
    if len(word) > 5 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ied"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 4 and word.endswith("es"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s"):
        return word[:-1]
    return word


def _question_is_grounded(question, passage):
    """Reject questions containing unsupported topic words or generic metadata."""
    stop_words = {
        "what", "how", "why", "when", "where", "who", "which",
        "the", "a", "an", "and", "or", "but", "of", "to", "in",
        "on", "at", "for", "from", "with", "by", "as", "is", "are",
        "was", "were", "be", "been", "being", "do", "does", "did",
        "can", "could", "may", "might", "will", "would", "should",
        "their", "there", "they", "them", "it", "its", "this", "that",
        "these", "those", "into", "about", "after", "before", "during",
        "some", "any", "one", "two", "three", "used", "using",
    }

    # These words express the relation being asked about. They may be absent
    # verbatim while the technical subject itself must still occur in the text.
    relation_words = {
        "purpose", "function", "role", "work", "works", "working",
        "use", "uses", "used", "using", "perform", "performs",
        "performed", "operate", "operates", "operated", "organize",
        "organized", "organises", "organised", "store", "stores",
        "stored", "contain", "contains", "contained", "include",
        "includes", "included", "consist", "consists", "consisted",
        "define", "defined", "definition", "mean", "means", "meaning",
        "represent", "represents", "represented", "called", "known",
        "stand", "stands", "standing", "update", "updates", "updated",
        "create", "creates", "created", "generate", "generates",
        "generated", "process", "processes", "processed", "method",
        "methods", "approach", "approaches", "technique", "techniques",
        "step", "steps", "difference", "differences", "example", "examples",
        "require", "requires", "required", "provide", "provides",
        "provided", "support", "supports", "supported", "enable", "enables",
        "coordinate", "coordinates", "coordinated", "coordinating",
    }

    question_text = str(question or "").strip()

    # Reject vague references and conversational wording that do not identify
    # a clear technical subject (for example, "How do we maintain the top ones?").
    if re.search(
        r"\b(?:we|us|our|you|your|ones|things?|stuff)\b|"
        r"\b(?:top|main|important)\s+ones\b",
        question_text,
        flags=re.IGNORECASE,
    ):
        return False

    question_words = re.findall(r"[A-Za-z][A-Za-z0-9]*", question_text)
    passage_words = re.findall(r"[A-Za-z][A-Za-z0-9]*", str(passage or ""))

    content_words = [
        word.lower() for word in question_words
        if word.lower() not in stop_words and len(word) > 2
    ]
    if not content_words:
        return False

    passage_roots = {_question_word_root(word) for word in passage_words}

    unsupported = []
    matched = []
    for word in content_words:
        lower = word.lower()
        root = _question_word_root(lower)
        if root in passage_roots or lower in relation_words:
            if root in passage_roots:
                matched.append(lower)
            continue
        unsupported.append(lower)

    # Do not allow the model to invent the subject of the question.
    if unsupported:
        return False

    # Most questions should mention at least two source-specific words.
    # A recognized acronym is allowed as the single subject word.
    contains_acronym = any(
        acronym.lower() in {word.lower() for word in question_words}
        for acronym in KNOWN_ACRONYM_EXPANSIONS
    )
    if len(set(matched)) < 2 and not contains_acronym:
        return False

    # Reject generic questions about document metadata rather than lecture content.
    if re.search(
        r"\b(book|chapter|lecture|author|title|name of the file|file name)\b",
        question,
        flags=re.IGNORECASE,
    ):
        return False

    return True


def generate_question(passage, previous_questions=None):
    """Generate one specific, positive question grounded in the passage."""
    passage = str(passage or "").strip()
    if not passage:
        return ""

    previous_questions = previous_questions or []

    # Prefer a precise template when the lecture contains a structured heading
    # such as: "Earlybird: Real-time search at Twitter".
    structured_question = heading_fact_question(passage)
    if structured_question and not any(
        normalize(structured_question) == normalize(old)
        for old in previous_questions
    ):
        return structured_question

    previous_text = "\n".join(
        f"- {question}" for question in previous_questions
    ) or "None"

    prompt_templates = [
        (
            "Write ONE short factual question whose answer is ONE specific fact "
            "stated in the passage. Ask about one named technical concept, "
            "method, action, structure, or individual item from a list. Reuse "
            "the key technical terms from the passage. Do NOT ask for a whole "
            "list, such as 'What are the requirements/features?'. Do not ask "
            "about the book, chapter, lecture title, or author. Use correct "
            "English grammar. Return only one question."
        ),
        (
            "Based only on the passage, ask ONE direct question about one "
            "specific fact or ONE item within a list. The question must have "
            "one short answer. Do not ask for multiple requirements or features "
            "together. Include the exact technical subject. Return only the question."
        ),
        (
            "Turn one clearly stated technical fact or one list item in the "
            "passage into ONE simple educational question. Do not ask for an "
            "entire list. Do not invent a topic or ask a general question. "
            "Return only the question."
        ),
        (
            "Ask ONE precise question about a specific concept or action "
            "explicitly mentioned in the passage. Use the same technical "
            "terms used by the passage. The answer must be short and direct."
        ),
    ]

    previous_keys = [normalize(item) for item in previous_questions]

    for attempt, instruction in enumerate(prompt_templates):
        prompt = (
            f"{instruction}\n"
            "Use only information from the passage. Do not use NOT, EXCEPT, "
            "FALSE, LEAST, INCORRECT, or WRONG. Do not repeat an earlier question.\n"
            f"Earlier questions to avoid: {previous_text}\n\n"
            f"Passage: {passage}\n\n"
            "Question:"
        )

        result = run_model(
            prompt,
            max_new_tokens=45,
            sampling=(attempt > 0),
        )
        result = clean_single_line(result)
        result = remove_label(result, ["question"])

        if "?" not in result:
            continue
        result = result.split("?", 1)[0].strip() + "?"

        if not re.match(r"^(What|How|Why|When)\b", result, flags=re.IGNORECASE):
            continue

        # Reject malformed "How is [noun phrase]?" outputs, which do not
        # ask a complete process question and often mismatch the answer.
        if re.match(
            r"^How is (?:[A-Z][A-Za-z0-9-]*'s\s+)?[A-Za-z][A-Za-z0-9-]*(?:\s+[A-Za-z][A-Za-z0-9-]*){0,3}\?$",
            result,
            flags=re.IGNORECASE,
        ):
            continue

        if len(result.split()) < 5 or len(result.split()) > 22:
            continue
        if is_broad_list_question(result):
            continue
        if is_negative_question(result):
            continue
        if re.search(
            r"\b(which of the following|select the correct|choose the correct)\b|"
            r"\boptions?\s*:|(?:^|\s)[A-D][.)]\s+",
            result,
            flags=re.IGNORECASE,
        ):
            continue
        if not _question_is_grounded(result, passage):
            continue

        result_key = normalize(result)
        if not result_key:
            continue

        duplicate = any(
            old_key and SequenceMatcher(None, result_key, old_key).ratio() >= 0.85
            for old_key in previous_keys
        )
        if duplicate:
            continue

        return result

    return ""



# ---------------------------------

# Generate Correct Answer

# ---------------------------------



def generate_correct_answer(passage, question):
    heading_fact = extract_named_heading_fact(passage)
    if heading_fact:
        expected_question = (
            f"What does {heading_fact['entity']} provide at "
            f"{heading_fact['context']}?"
        )
        if normalize(question) == normalize(expected_question):
            return heading_fact["fact"]

    known_expansion = get_known_acronym_expansion(passage, question)
    if known_expansion:
        return known_expansion

    prompt = (
        "Answer the exact question using only the passage.\n"
        "Return one short answer phrase, usually 2 to 10 words.\n"
        "Do not combine separate facts. Do not explain.\n"
        "Do not invent or add information. Return only the answer.\n\n"
        f"Passage: {passage}\n"
        f"Question: {question}\n"
        "Answer:"
    )

    for _ in range(4):
        result = clean_single_line(run_model(prompt, max_new_tokens=30))
        result = remove_label(
            result,
            ["correct answer", "model answer", "the answer", "answer"],
        )
        result = result.strip(" \t\n.,:;-\"'()[]")

        if not result or len(result.split()) > 12:
            continue
        if re.fullmatch(r"(?:[A-D]|[1-4])[.):]?", result, flags=re.IGNORECASE):
            continue
        if re.match(r"^(?:option|choice)\s+[A-D1-4]\b", result, flags=re.IGNORECASE):
            continue
        if "?" in result or not phrase_is_grounded(result, passage, min_ratio=0.5):
            continue
        return result

    return ""


# ---------------------------------

# Verify Correct Answer

# ---------------------------------



def verify_correct_answer(passage, question, answer):
    heading_fact = extract_named_heading_fact(passage)
    if heading_fact:
        expected_question = (
            f"What does {heading_fact['entity']} provide at "
            f"{heading_fact['context']}?"
        )
        if normalize(question) == normalize(expected_question):
            return normalize(answer) == normalize(heading_fact["fact"])

    known_expansion = get_known_acronym_expansion(passage, question)
    if known_expansion and normalize(answer) == normalize(known_expansion):
        return True

    if not phrase_is_grounded(answer, passage, min_ratio=0.5):
        return False

    prompt = (
        "Check whether the proposed answer directly answers the question "
        "and is supported by the passage.\n"
        "Reply YES only if it is clearly correct. Otherwise reply NO.\n"
        "Return only YES or NO.\n\n"
        f"Passage: {passage}\n"
        f"Question: {question}\n"
        f"Proposed answer: {answer}\n"
        "Verdict:"
    )
    verdict = clean_single_line(run_model(prompt, max_new_tokens=5)).upper()
    return verdict == "YES"


# Detect Similar Answer Choices
# ---------------------------------

def option_content_words(value):
    """Return simplified content words for conservative option comparison."""
    stop_words = {
        "a", "an", "the", "and", "or", "but", "of", "to", "in",
        "on", "at", "for", "from", "with", "by", "as", "is", "are",
        "was", "were", "be", "been", "being", "do", "does", "did",
        "it", "its", "this", "that", "these", "those", "what", "which",
        "who", "how", "when", "where", "why", "can", "could", "may",
        "might", "will", "would", "should", "must", "their", "there",
        "they", "them", "we", "you", "he", "she", "i", "our", "your",
        "one", "ones", "such", "all", "now", "than", "then"
    }
    result = set()
    for word in re.findall(r"[a-z0-9]+", str(value or "").lower()):
        if word in stop_words or len(word) < 3:
            continue
        if len(word) > 5 and word.endswith("ing"):
            word = word[:-3]
        elif len(word) > 4 and word.endswith("ed"):
            word = word[:-2]
        elif len(word) > 4 and word.endswith("es"):
            word = word[:-2]
        elif len(word) > 3 and word.endswith("s"):
            word = word[:-1]
        result.add(word)
    return result

def options_too_similar(first, second):
    """Reject options that repeat most of the same meaningful words."""
    first_words = option_content_words(first)
    second_words = option_content_words(second)
    if not first_words or not second_words:
        return False
    overlap = len(first_words & second_words)
    return overlap / min(len(first_words), len(second_words)) >= 0.60


def _grounding_tokens(text):
    stop_words = {
        "the", "a", "an", "and", "or", "but", "of", "to", "in", "on",
        "at", "for", "from", "with", "by", "as", "is", "are", "was",
        "were", "be", "been", "being", "do", "does", "did", "it", "its",
        "this", "that", "these", "those", "what", "which", "who", "how",
        "when", "where", "why", "can", "could", "may", "might", "will",
        "would", "should", "must", "their", "there", "they", "them", "we",
        "you", "he", "she", "our", "your", "one", "ones", "such", "all",
    }
    words = re.findall(r"[A-Za-z][A-Za-z0-9-]*", str(text or "").lower())
    return {
        _question_word_root(word)
        for word in words
        if len(word) > 2 and word not in stop_words
    }


def phrase_is_grounded(phrase, passage, min_ratio=0.5, min_matches=2):
    """Require answer/distractor content words to occur in the source passage."""
    phrase_words = _grounding_tokens(phrase)
    source_words = _grounding_tokens(passage)
    if not phrase_words or not source_words:
        return False
    matches = phrase_words & source_words
    required = min(min_matches, len(phrase_words))
    return len(matches) >= required and (len(matches) / len(phrase_words)) >= min_ratio


# Validate Candidate Option

# ---------------------------------



def is_valid_option(candidate, correct_answer, options):

    candidate = clean_single_line(candidate)

    # An answer choice must be an answer phrase, not another question.
    if "?" in candidate or re.match(
        r"^(?:what|how|why|when|where|who|which)\b",
        candidate,
        flags=re.IGNORECASE,
    ):
        return None

    candidate = re.sub(

        r"^(?:(?:option\s+)?[1-3][.):]|[A-D][.):])\s*",

        "",

        candidate,

        flags=re.IGNORECASE

    )



    candidate = remove_label(

        candidate,

        ["wrong answer", "option", "answer"]

    )



    candidate = candidate.strip(" \t\n.,:;-\"'()[]")



    key = normalize(candidate)

    correct_key = normalize(correct_answer)



    if not key:

        return None



    words = candidate.split()



    if len(words) < 2 or len(words) > 12:

        return None



    if any(

        len(word) == 1 and word.lower() not in ("a", "i")

        for word in words

    ):

        return None



    if re.search(r"[.!?].+[.!?]", candidate):

        return None



    if key in ("alloftheabove", "noneoftheabove"):

        return None



    if correct_key:

        if key == correct_key:

            return None



        similarity = SequenceMatcher(

            None,

            key,

            correct_key

        ).ratio()



        if similarity >= 0.90 or options_too_similar(candidate, correct_answer):
            return None



    for old_option in options:

        old_key = normalize(old_option)



        if key == old_key:

            return None



        similarity = SequenceMatcher(

            None,

            key,

            old_key

        ).ratio()



        if similarity >= 0.90 or options_too_similar(candidate, old_option):
            return None



    return candidate





# ---------------------------------

# Verify a Wrong Option

# ---------------------------------



def is_definitely_wrong_option(

    passage,

    question,

    correct_answer,

    candidate

):

    # A distractor must come from the lecture text; don't accept model-invented phrases.
    if not phrase_is_grounded(candidate, passage, min_ratio=0.5):
        return False

    prompt = (

        "Evaluate the proposed multiple-choice option.\n"

        "Decide whether this option could also be a correct answer "

        "to the question based on the passage.\n"

        "If it is correct, partly correct, equivalent to the correct "

        "answer, or reasonably answers the question, reply YES.\n"

        "Reply NO only if it is clearly an incorrect answer.\n"

        "Return only YES or NO.\n\n"

        f"Passage: {passage}\n"

        f"Question: {question}\n"

        f"Known correct answer: {correct_answer}\n"

        f"Proposed option: {candidate}\n"

        "Could this option also be correct? "

    )



    verdict = clean_single_line(

        run_model(prompt, max_new_tokens=5)

    ).upper()



    # Accept only the exact word NO, optionally followed by punctuation.
    # Explanatory or uncertain responses remain rejected.
    return bool(re.fullmatch(r"NO[.!]?", verdict.strip()))


def verify_single_correct_option(passage, question, options, correct_answer):
    """Require an independent whole-set audit to identify exactly one correct option."""
    if len(options) != 4 or correct_answer not in options:
        return False
    if is_broad_list_question(question):
        return False

    expected_letter = "ABCD"[options.index(correct_answer)]
    option_lines = "\n".join(
        f"{letter}. {option}"
        for letter, option in zip("ABCD", options)
    )

    audit_prompts = [
        (
            "You are validating a single-answer multiple-choice question.\n"
            "Check EVERY option independently against the passage and the exact question.\n"
            "An option counts as correct if it directly answers the question, is a valid partial answer, "
            "or could reasonably be accepted by a teacher.\n"
            "If exactly one option is correct, return ONLY its letter (A, B, C, or D).\n"
            "If two or more options are correct, return MULTIPLE. If none is correct, return NONE.\n\n"
            f"Passage: {passage}\nQuestion: {question}\nOptions:\n{option_lines}\n"
            "Correct option letter:"
        ),
        (
            "Perform a strict second review of this single-answer MCQ.\n"
            "Do not choose the intended answer merely because it is labelled as correct. "
            "Inspect all four options. If another option is also a true, relevant answer to the question, "
            "the item has multiple correct answers.\n"
            "Return only one letter if there is exactly one defensible answer; otherwise return MULTIPLE or NONE.\n\n"
            f"Source passage: {passage}\nQuestion: {question}\nOptions:\n{option_lines}\n"
            "Unique answer:"
        ),
    ]

    for prompt in audit_prompts:
        verdict = clean_single_line(
            run_model(prompt, max_new_tokens=8, sampling=False)
        ).upper().strip(" .:;\t")

        if verdict in ("MULTIPLE", "NONE"):
            return False

        match = re.fullmatch(r"(?:ONLY\s+)?([A-D])", verdict)
        if not match or match.group(1) != expected_letter:
            return False

    return True





# ---------------------------------

# Extract Numbered Options

# ---------------------------------





def extract_numbered_options(raw_output):

    raw_output = str(raw_output or "").strip()



    if not raw_output:

        return []



    raw_output = raw_output.replace("\r\n", "\n").replace("\r", "\n")



    candidates = []

    seen = set()



    def add_candidate(value):

        value = str(value or "").strip()



        value = re.sub(

            r"^(?:[-*•]\s*)+",

            "",

            value

        )



        value = re.sub(

            r"^(?:(?:option\s+)?(?:[1-4]|[A-D])[.)\-:]\s*)+",

            "",

            value,

            flags=re.IGNORECASE

        )



        value = clean_single_line(value)

        value = value.strip(" \t\n.,:;-\"'()[]")



        if not value:

            return



        key = normalize(value)



        if key and key not in seen:

            seen.add(key)

            candidates.append(value)



    # Case 1: Numbered choices written on separate lines.

    for line in raw_output.splitlines():

        line = line.strip()



        match = re.match(

            r"^(?:[1-4]|[A-D])[.)-]\s*(.+)$",

            line,

            flags=re.IGNORECASE

        )



        if match:

            add_candidate(match.group(1))



    if candidates:

        return candidates



    # Case 2: Choices separated by --- or \*\*\* or \_\_\_.

    if re.search(

        r"(?m)^\s*(?:-{3,}|\*{3,}|_{3,})\s*$",

        raw_output

    ):

        blocks = re.split(

            r"(?m)^\s*(?:-{3,}|\*{3,}|_{3,})\s*$",

            raw_output

        )



        for block in blocks:

            block = block.strip()



            if not block:

                continue



            for line in block.splitlines():

                line = line.strip()



                if "|" in line:

                    for part in line.split("|"):

                        add_candidate(part)

                else:

                    add_candidate(line)



        return candidates



    # Case 3: Choices separated by | or written as bullet lines.

    lines = [

        line.strip()

        for line in raw_output.splitlines()

        if line.strip()

    ]



    for line in lines:

        if "|" in line:

            for part in line.split("|"):

                add_candidate(part)

        else:

            add_candidate(line)



    if candidates:

        return candidates



    # Case 4: Numbered choices written inline.

    pattern = re.compile(

        r"(?:^|\s)(?:[1-4]|[A-D])[.)-]\s*(.*?)"

        r"(?=(?:\s+(?:[1-4]|[A-D])[.)-]\s*)|$)",

        flags=re.IGNORECASE | re.DOTALL

    )



    inline_matches = pattern.findall(raw_output)



    if inline_matches:

        for match in inline_matches:

            add_candidate(match)



        return candidates



    # Case 5: A single unnumbered choice.

    add_candidate(raw_output)



    return candidates



# ---------------------------------

# Generate Wrong Options

# ---------------------------------



def _looks_like_answer_phrase(value):
    """Keep short source phrases; reject sentence fragments and corrupted prose."""
    value = clean_single_line(value).strip(" \t\n-–—:;,.•▪")
    words = value.split()
    if not (2 <= len(words) <= 9):
        return False
    if re.search(r"[?:]|https?://|www\.", value, flags=re.IGNORECASE):
        return False
    if re.match(
        r"^(?:requirements?|features?|steps?|components?|chapter|section|each|every|two|three)\b",
        value,
        flags=re.IGNORECASE,
    ):
        return False
    if re.match(
        r"^(?:but|however|therefore|although|because|when|while|if|they|we|you|it|this|that)\b",
        value,
        flags=re.IGNORECASE,
    ):
        return False
    # Sentence-like clauses are poor options even when most words occur in the source.
    if re.search(
        r"\b(?:is|are|was|were|does|do|did|has|have|had|because|therefore|"
        r"although|however|called|assigns?|breaks?|reconstructs?|deletes?|"
        r"provides?|consists?|contains?|includes?|requires?|allows?|makes?|"
        r"stores?|supports?|uses?|performs?|creates?|generates?|holding|"
        r"constructed|indexed|sorted|organized|organised|ordered)\b",
        value,
        flags=re.IGNORECASE,
    ):
        return False
    if value.endswith((".", "?", "!")):
        return False
    return True


def _option_length_compatible(candidate, correct_answer):
    """Reject distractors that are much longer/shorter than the answer phrase."""
    candidate_count = len(str(candidate or "").split())
    answer_count = len(str(correct_answer or "").split())
    if not candidate_count or not answer_count:
        return False
    allowed_difference = max(3, min(5, answer_count))
    return abs(candidate_count - answer_count) <= allowed_difference


def _source_option_segments(passage):
    """Create candidate distractors only from compact, source-grounded phrases."""
    source = str(passage or "").replace("\r\n", "\n").replace("\r", "\n")
    source = source.replace("\x0c", "\n")

    # Keep bullet and sentence boundaries, then extract complete phrases and
    # meaningful list components without asking the model to invent text.
    raw_segments = re.split(
        r"[▪•●◦]+|\n+|(?<=[.!?;])\s+(?=[A-Z0-9])",
        source,
    )
    candidates = []
    seen = set()

    def add(value):
        value = clean_single_line(value).strip(" \t\n-–—:;,.•▪")
        value = re.sub(
            r"^(?:sec(?:tion)?\.?\s*\d+(?:\.\d+)*|chapter\s+\d+)\s*",
            "",
            value,
            flags=re.IGNORECASE,
        )
        value = re.sub(r"^\d+\s+introduction\s+to\s+", "", value, flags=re.IGNORECASE)
        value = value.strip(" \t\n-–—:;,.•▪")

        if not _looks_like_answer_phrase(value):
            return
        if not phrase_is_grounded(value, source, min_ratio=0.80, min_matches=2):
            return

        key = normalize(value)
        if key and key not in seen:
            seen.add(key)
            candidates.append(value)

    for raw in raw_segments:
        segment = clean_single_line(raw).strip(" \t-–—:;,.•▪")
        if not segment:
            continue
        if re.match(
            r"^(?:sec\.?\s*\d|chapter\s+\d|introduction\s+to\b)",
            segment,
            flags=re.IGNORECASE,
        ):
            continue

        # Entire short noun phrase / bullet.
        add(segment)

        # Split coordinated lists into independent phrases.
        for piece in re.split(r"\s*(?:,|;|\band\b|\bor\b)\s*", segment, flags=re.IGNORECASE):
            add(piece)

        # Extract useful noun phrases from common source constructions.
        patterns = (
            r"\bconsists?\s+of\s+(.+)$",
            r"\b(?:includes?|contains?)\s+(.+)$",
            r"\b(?:sorted|organized|organised|stored|ordered)\s+(?:in|by|as)\s+(.+)$",
            r"\bserved\s+by\s+(.+)$",
            r"\bassigned\s+(?:a|an|the)?\s*(.+)$",
            r"\b(?:reconstruct|reconstructing)\s+(.+)$",
            r"\b(?:break|divide|split)\s+(?:up\s+)?(?:the\s+)?(.+?)\s+into\s+",
            r"\binto\s+(.+)$",
            r"\b(?:is|are|was|were)\s+(.+)$",
        )
        for pattern in patterns:
            match = re.search(pattern, segment, flags=re.IGNORECASE)
            if match:
                add(match.group(1))

        # Extract the grammatical subject before a finite verb. This captures
        # technical noun phrases such as "Positional indexes" from a sentence
        # without cutting arbitrary word windows across commas or headings.
        subject_pattern = re.compile(
            r"^\s*(?P<subject>[A-Za-z][A-Za-z0-9-]*(?:\s+[A-Za-z][A-Za-z0-9-]*){1,5}?)"
            r"\s+(?:is|are|was|were|has|have|consists|contains|includes|"
            r"provides|assigns|stores|supports|uses|performs|creates|generates|"
            r"requires|allows|makes|constructs|constructed|sorted|organized|organised)\b",
            flags=re.IGNORECASE,
        )
        subject_match = subject_pattern.search(segment)
        if subject_match:
            subject = re.sub(
                r"^(?:the|a|an|each|every)\s+",
                "",
                subject_match.group("subject"),
                flags=re.IGNORECASE,
            )
            add(subject)


    return candidates


def generate_wrong_options(passage, question, correct_answer):
    """Build three compact, stylistically compatible distractors from source phrases."""
    options = []
    rejected = []
    candidate_pool = _source_option_segments(passage)

    # Prefer options of a similar length to the correct answer. The previous
    # longest-first ordering favored whole sentences and made choices uneven.
    answer_count = len(correct_answer.split())
    candidate_pool = sorted(
        candidate_pool,
        key=lambda item: (
            abs(len(item.split()) - answer_count),
            len(item.split()),
            len(item),
        ),
    )

    audit_log = ["Source-derived candidate options:"]
    audit_attempts = 0

    for candidate_text in candidate_pool:
        if len(options) == 3:
            break
        if not _option_length_compatible(candidate_text, correct_answer):
            continue
        if not _looks_like_answer_phrase(candidate_text):
            continue

        candidate = is_valid_option(candidate_text, correct_answer, options)
        if not candidate:
            continue

        audit_attempts += 1
        if is_definitely_wrong_option(passage, question, correct_answer, candidate):
            options.append(candidate)
            audit_log.append(f"ACCEPTED: {candidate}")
        else:
            rejected.append(candidate)
            audit_log.append(f"REJECTED: {candidate}")

        # A wider but bounded pool helps find three valid alternatives without
        # making local FLAN-T5 generation excessively slow.
        if audit_attempts >= 20:
            break

    if len(options) < 3:
        audit_log.append(
            f"Only {len(options)} source-grounded, length-compatible distractor(s) passed validation; "
            "no invented options were added."
        )

    return options, "\n".join(audit_log)


# Generate One MCQ

# ---------------------------------



def generate_one_mcq(passage, question_number=1, previous_questions=None):
    """Generate one MCQ; retry a new question if answer or distractors fail."""
    rejected_questions = list(previous_questions or [])
    last_question = ""
    last_answer = ""
    last_failure = "Could not create a verified question and answer."
    last_raw_options = ""

    for attempt in range(3):
        question = generate_question(
            passage,
            previous_questions=rejected_questions,
        )

        if not question:
            last_failure = "Could not create a specific question grounded in the passage."
            continue

        last_question = question
        correct_answer = generate_correct_answer(passage, question)
        last_answer = correct_answer

        if not correct_answer or len(correct_answer.split()) > 15:
            rejected_questions.append(question)
            last_failure = "The generated answer was empty or invalid."
            continue

        if not verify_correct_answer(passage, question, correct_answer):
            rejected_questions.append(question)
            last_failure = "The proposed answer could not be verified against the passage."
            continue

        question_terms = _grounding_tokens(question)
        answer_terms = _grounding_tokens(correct_answer)
        if answer_terms and len(answer_terms) >= 2:
            answer_in_question = len(answer_terms & question_terms) / len(answer_terms)
            if answer_in_question >= 0.80:
                rejected_questions.append(question)
                last_failure = "The question gives away most of its own answer."
                continue

        wrong_options, raw_output = generate_wrong_options(
            passage,
            question,
            correct_answer,
        )
        last_raw_options = raw_output

        if len(wrong_options) != 3:
            rejected_questions.append(question)
            last_failure = (
                "Could not verify three clearly incorrect and distinct options. "
                f"Only {len(wrong_options)} option(s) passed validation."
            )
            continue

        options = [correct_answer] + wrong_options

        # Final whole-set audit: exactly one option must answer the question.
        if not verify_single_correct_option(
            passage,
            question,
            options,
            correct_answer,
        ):
            rejected_questions.append(question)
            last_failure = (
                "The options did not pass the single-correct-answer audit. "
                "The question may be too broad or more than one option may be defensible."
            )
            continue

        seed_text = passage + question + str(question_number)
        seed = int.from_bytes(
            hashlib.sha256(seed_text.encode("utf-8")).digest()[:8],
            "big",
        )
        rng = random.Random(seed)
        rng.shuffle(options)

        correct_index = options.index(correct_answer)
        correct_letter = "ABCD"[correct_index]
        option_lines = "\n".join(
            f"{letter}. {option}"
            for letter, option in zip("ABCD", options)
        )

        return (
            f"MCQ {question_number}\n\n"
            f"Question: {question}\n\n"
            f"{option_lines}\n\n"
            f"Correct Answer: {correct_letter}. {correct_answer}\n\n"
            "AI GENERATED DRAFT - Teacher review required."
        )

    failure_text = (
        f"MCQ {question_number}\n"
        f"Generation failed after 3 attempt(s): {last_failure}"
    )
    if last_question:
        failure_text += f"\nQuestion: {last_question}"
    if last_answer:
        failure_text += f"\nProposed answer: {last_answer}"
    if last_raw_options:
        failure_text += f"\nLast distractor output: {last_raw_options}"
    return failure_text



# Generate Multiple MCQs

# ---------------------------------



def generate_multiple_mcqs(text, count=1):
    """Generate up to count unique, fully validated MCQs from lecture passages."""
    passages = split_lecture(text)

    if not passages:
        return "Generation failed: No lecture passages found."

    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        return "Generation failed: Invalid question count."

    # A short lecture may still yield valid questions. Keep the available
    # results and report a shortfall instead of rejecting the whole batch.

    results = []
    previous_questions = []
    failures = []

    # Try additional passages if one passage does not yield a valid MCQ.
    # A small buffer helps avoid stopping after the first failed passages.
    # Search more passages before reporting failure. MCQ quality varies by topic;
    # a question that cannot be safely built from one passage should not prevent
    # the generator from using a different, well-supported passage.
    max_passages_to_try = min(len(passages), max(count * 3, count + 7))

    for passage in passages[:max_passages_to_try]:
        if len(results) >= count:
            break

        question_number = len(results) + 1
        result = generate_one_mcq(
            passage,
            question_number=question_number,
            previous_questions=previous_questions,
        )

        match = re.search(
            r"^Question:\s*(.+\?)\s*$",
            result,
            flags=re.MULTILINE,
        )

        if not match or re.search(r"\bGeneration failed\b", result, flags=re.IGNORECASE):
            failures.append(result)
            continue

        question = match.group(1).strip()
        question_key = normalize(question)
        duplicate = any(
            SequenceMatcher(None, question_key, normalize(old)).ratio() >= 0.85
            for old in previous_questions
        )
        if duplicate:
            failures.append(f"Skipped duplicate question: {question}")
            continue

        previous_questions.append(question)
        results.append(result)

    if len(results) == count:
        return "\n\n".join(results)

    summary = (
        f"\n\nGeneration incomplete: {len(results)} of {count} "
        "requested MCQs passed validation. "
        "The system did not force invalid questions or options."
    )
    if failures:
        summary += "\n\nFailure details:\n" + "\n\n".join(failures[:3])

    return ("\n\n".join(results) if results else "") + summary



# ---------------------------------
# Extract complete source lists for list-based essay questions
# ---------------------------------

def extract_heading_list_items(passage, question):
    """Extract only the requested source list, stopping at the next prose topic."""
    list_terms = (
        "requirements", "features", "steps", "components",
        "advantages", "disadvantages", "characteristics", "benefits",
        "factors", "limitations",
    )
    question_lower = str(question or "").lower()
    requested_term = next(
        (term for term in list_terms if re.search(rf"\b{term}\b", question_lower)),
        None,
    )
    if not requested_term:
        return []

    # Split at actual bullet markers, line breaks, and semicolons. This keeps
    # adjacent explanatory sentences from being appended to the requested list.
    segments = re.split(r"\s*[▪•●◦]\s*|\n+|;\s*", str(passage or ""))
    items = []
    collecting = False

    # These verbs usually indicate that the list has ended and explanatory
    # prose about a new concept has begun. The requested slide's four
    # real-time-search requirements are noun phrases, not full sentences.
    prose_verbs = re.compile(
        r"\b(?:is|are|was|were|consists|contain|contains|include|includes|"
        r"provide|provides|require|requires|use|uses|hold|holds|holding|"
        r"store|stores|support|supports|allow|allows|make|makes|can|will|"
        r"does|do|has|have)\b",
        flags=re.IGNORECASE,
    )

    for raw_segment in segments:
        segment = clean_single_line(raw_segment).strip(" \t-–—:;,.•▪")
        if not segment:
            continue

        if not collecting:
            if re.search(rf"\b{requested_term}\b", segment, flags=re.IGNORECASE):
                collecting = True
            continue

        # Stop when a new section or document footer begins.
        if re.match(
            r"^(?:sec\.?\s*\d|chapter\s+\d|introduction\s+to\b|"
            r"references\b|contents\b)",
            segment,
            flags=re.IGNORECASE,
        ):
            break
        if re.match(r"^[A-Z][A-Za-z0-9 ._-]{1,45}:\s+\S", segment):
            break

        # Once a list has at least two entries, stop before collecting a new
        # full sentence (for example, 'Earlybird consists of...').
        if len(items) >= 2 and prose_verbs.search(segment):
            break

        segment = re.sub(
            r"\s+\d+\s+(?:introduction\s+to|sec\.?\s*\d).*$",
            "",
            segment,
            flags=re.IGNORECASE,
        ).strip(" \t-–—:;,.•▪")

        words = segment.split()
        if len(words) < 2:
            continue
        if len(words) > 18:
            break
        if not phrase_is_grounded(segment, passage, min_ratio=0.75, min_matches=2):
            continue

        key = normalize(segment)
        if key and all(normalize(old) != key for old in items):
            items.append(segment)
        if len(items) >= 8:
            break

    return items if len(items) >= 2 else []


def explanation_is_distinct(explanation, statement):
    """Reject an explanation that merely repeats or lightly paraphrases the statement."""
    explanation_key = normalize(explanation)
    statement_key = normalize(statement)
    if not explanation_key or not statement_key:
        return False
    if explanation_key == statement_key:
        return False
    if SequenceMatcher(None, explanation_key, statement_key).ratio() >= 0.78:
        return False

    explanation_words = _grounding_tokens(explanation)
    statement_words = _grounding_tokens(statement)
    if statement_words:
        overlap = len(explanation_words & statement_words)
        if overlap / len(statement_words) >= 0.80:
            return False
    return True


# ---------------------------------
# Generate True / False and Essay
# ---------------------------------


def generate_ai_questions(text, question_type, count=1):
    """Generate grounded True/False or Essay items with explicit validation."""
    passages = split_lecture(text)
    if not passages:
        return "Generation failed: No lecture passages found."
    if question_type not in ("true_false", "essay"):
        return "Generation failed: Invalid question type."
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        return "Generation failed: Invalid question count."

    results = []
    failures = []
    max_passages_to_try = min(len(passages), max(count * 2, count + 2))

    for passage in passages[:max_passages_to_try]:
        if len(results) >= count:
            break

        if question_type == "true_false":
            item = ""
            for _ in range(3):
                statement = clean_single_line(run_model(
                    "Write ONE factual statement based only on the passage. "
                    "It may be true or false, but it must concern one specific fact. "
                    "Use one complete sentence. Return only the statement.\n\n"
                    f"Passage: {passage}\nStatement:",
                    max_new_tokens=45,
                ))
                statement = remove_label(statement, ["statement", "true or false statement"])
                statement = statement.strip(" \t\n-•")
                if not statement or len(statement.split()) < 5 or len(statement.split()) > 28:
                    continue
                if not phrase_is_grounded(statement, passage, min_ratio=0.35, min_matches=2):
                    continue

                verdict = clean_single_line(run_model(
                    "Decide whether this statement is true or false according only to the passage. "
                    "Reply with exactly one word: True or False.\n\n"
                    f"Passage: {passage}\nStatement: {statement}\nAnswer:",
                    max_new_tokens=5,
                )).strip().lower()
                match = re.fullmatch(r"(true|false)[.!]?$", verdict)
                if not match:
                    continue
                answer = match.group(1).capitalize()

                explanation = ""
                for explanation_attempt in range(3):
                    explanation_prompt = (
                        "Explain the answer in ONE short sentence using a separate supporting detail "
                        "from the passage. Do NOT repeat, restate, or paraphrase the statement. "
                        "For a True answer, explain the supporting reason or consequence. "
                        "Use only information explicitly present in the passage. "
                        "If no separate supporting detail exists, return exactly NEEDS_MORE_CONTEXT.\n\n"
                        f"Passage: {passage}\nStatement: {statement}\nAnswer: {answer}\nExplanation:"
                    )
                    candidate_explanation = clean_single_line(
                        run_model(explanation_prompt, max_new_tokens=60)
                    )
                    candidate_explanation = remove_label(
                        candidate_explanation, ["explanation"]
                    ).strip()

                    if candidate_explanation.upper() == "NEEDS_MORE_CONTEXT":
                        continue
                    if not explanation_is_distinct(candidate_explanation, statement):
                        continue
                    if not phrase_is_grounded(
                        candidate_explanation, passage, min_ratio=0.30, min_matches=2
                    ):
                        continue
                    explanation = candidate_explanation
                    break

                if not explanation:
                    continue

                item = (
                    f"Question {len(results) + 1}:\n"
                    f"Statement: {statement}\n"
                    f"Answer: {answer}\n"
                    f"Explanation: {explanation}"
                )
                break

            if not item:
                failures.append("True/False item failed source-grounding or format validation.")
                continue

        else:
            item = ""
            question = ""
            for _ in range(4):
                question = clean_single_line(run_model(
                    "Write ONE short essay or short-answer question about a specific concept, "
                    "method, process, or fact explicitly stated in the passage. "
                    "Use correct English grammar. The question must be answerable from the passage. "
                    "Return only one question ending with a question mark.\n\n"
                    f"Passage: {passage}\nQuestion:",
                    max_new_tokens=45,
                ))
                question = remove_label(question, ["question"])
                if "?" in question:
                    question = question.split("?", 1)[0].strip() + "?"
                if (
                    question
                    and len(question.split()) >= 5
                    and len(question.split()) <= 24
                    and _question_is_grounded(question, passage)
                ):
                    break
                question = ""

            if not question:
                failures.append("Essay question failed source-grounding validation.")
                continue

            # For questions asking for a list (requirements, features, steps, etc.),
            # prefer the complete source list over a model summary that may omit items.
            source_list_items = extract_heading_list_items(passage, question)
            if source_list_items:
                model_answer = "; ".join(source_list_items)
            else:
                answer_prompt = (
                    "Write a complete model answer in 2 to 5 sentences. "
                    "Answer every part of the question using only the passage. "
                    "If the passage gives a list, include EVERY listed item; do not omit any. "
                    "Do not add facts that are not stated in the passage.\n\n"
                    f"Passage: {passage}\nQuestion: {question}\nModel answer:"
                )
                model_answer = clean_output(run_model(answer_prompt, max_new_tokens=160))
                model_answer = remove_label(model_answer, ["model answer", "answer"])

            if (
                not model_answer
                or len(model_answer.split()) < 5
                or not phrase_is_grounded(model_answer, passage, min_ratio=0.30, min_matches=2)
            ):
                failures.append("Essay model answer failed source-grounding validation.")
                continue

            item = (
                f"Question {len(results) + 1}:\n"
                f"Question: {question}\n"
                f"Model Answer: {model_answer}"
            )

        results.append(item)

    if len(results) == count:
        return "\n\n".join(results)

    summary = (
        f"Generation incomplete: {len(results)} of {count} requested "
        f"{question_type.replace('_', ' ')} question(s) passed validation. "
        "The system did not force unsupported output."
    )
    if failures:
        summary += "\n\nFailure details:\n" + "\n".join(failures[:5])
    return ("\n\n".join(results) + "\n\n" if results else "") + summary


# ---------------------------------

# Main Function

# ---------------------------------



_BULLETS = r"\u25aa\u2022\u25cf\u25e6\u2023"
_AUTO_STOP_LABELS = re.compile(
    r"^(?:actually|another phase|answer|assumption|basic idea|conclusion|estimate|example|exercise|"
    r"first|for web.scale|in reality|introduction|key idea|next|no|note|notation|one possibility|"
    r"original publication|our assumption|reduce|requires|summary|therefore|this|thus|yes)\b",
    re.I,
)

def _term_key(value):
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))

def _exact_source_facts(text):
    """Return distinct named facts copied from clear lecture definitions or labels."""
    lines = str(text or "").splitlines()
    facts = {}
    normalized_terms = set()
    for i, source in enumerate(lines):
        clean = source.strip()
        has_bullet = bool(re.match(rf"^[{_BULLETS}]", clean))
        clean = clean.lstrip(_BULLETS.encode().decode("unicode_escape")).strip()
        if re.search(r"\s{7,}", clean) or len(clean) > 210:
            continue
        label_value = re.fullmatch(
            r"([A-Za-z][A-Za-z0-9 /\-'–]{1,43}?)\s*:\s*(.*)", clean,
        )
        explicit = re.fullmatch(
            r"([A-Za-z][A-Za-z0-9 /\-'–]{1,43}?)\s+(?:is defined as|stands for)\s+(.+)",
            clean, flags=re.I,
        )
        if not (label_value or explicit):
            continue
        label, value = (explicit or label_value).groups()
        label = label.strip()
        acronym = bool(re.fullmatch(r"[A-Z]{2,8}", label))
        if _AUTO_STOP_LABELS.match(label) or len(label.split()) > 5 or (
            not acronym and any(ch.isdigit() for ch in label)
        ):
            continue
        if not (has_bullet or explicit or acronym or re.fullmatch(r"[A-Z][a-z]+[A-Za-z]*", label)):
            continue
        if re.search(r"\b(?:is|are|was|were|has|have|can|will|should|need)\b", label, re.I):
            continue
        # Slide captions can wrap. Only join short indented lines in the same column.
        indent = len(source) - len(source.lstrip())
        if not value or not re.search(r"[.!?]$", value):
            joined = 0
            for nxt in lines[i + 1:i + 6]:
                line = nxt.strip()
                if not line:
                    continue
                more_indent = (len(nxt) - len(nxt.lstrip())) > indent
                if (
                    re.match(rf"^[{_BULLETS}]", line) or ":" in line or joined == 2
                    or re.search(r"\s{7,}", line)
                    or (not more_indent and not (acronym and not value))
                    or (value and line[0].isupper() and not line.startswith("O("))
                    or len(value) + len(line) > 230
                ):
                    break
                value = (value + " " + line).strip()
                joined += 1
                if re.search(r"[.!?]$", line) and value.count("(") == value.count(")"):
                    break
        value = re.sub(r"\s+", " ", value).strip().rstrip(".")
        # If a wrapped line also begins the next explanation, keep only the
        # first complete sentence, not the beginning of a second statement.
        value = re.split(r"(?<![A-Za-z]\.[A-Za-z])\. +(?=[A-Z][a-z])", value, maxsplit=1)[0]
        value_words = re.findall(r"[A-Za-z]+", value)
        initials = "".join(w[0].upper() for w in value_words)
        # Expansion matching is exact: compress common hyphen word compounds
        # only by their initials, and reject partial/citation headings.
        expansion = acronym and initials == label
        if (
            not 2 <= len(value.split()) <= 25
            or value.endswith((",", ";"))
            or value.count("(") != value.count(")")
            or (len(value_words) < 2 and "=" in value)
            or re.search(r"\?|…|\.\.\.|→|[<>]|\b(?:et al|e\.g\.|our collection|this section)\b", value, re.I)
            or re.search(r"\b(?:the|a|an|to|of|for|or|and|in|with|at|as|by|from|per|so)$", value, re.I)
            or f" {_term_key(label)} " in f" {_term_key(value)} "
            or (acronym and not expansion and not explicit)
        ):
            continue
        # A bare title like "Topic: Index organization" is not a definition unless
        # accompanied by a specific description. Require at least four words.
        if not expansion and not explicit and not has_bullet and len(value_words) < 4:
            continue
        key = _term_key(label)
        existing = facts.get(key)
        pair = (label, value, expansion, explicit is not None)
        if existing is not None and _term_key(existing[1]) != _term_key(value):
            # Reject ambiguous pairs across repeated slides.
            normalized_terms.add(key)
        elif existing is None:
            facts[key] = pair
    return [pair for key, pair in facts.items() if key not in normalized_terms]

def _source_question(label, expansion, definition):
    if expansion:
        return f"What does {label} stand for?"
    if definition:
        return f"How does the lecture define {label}?"
    return f"What does the lecture say about {label}?"

def _extractive_questions(text, question_type, count):
    facts = _exact_source_facts(text)
    if question_type == "essay":
        facts = facts[2:] + facts[:2]
    elif question_type == "true_false":
        facts = facts[1:] + facts[:1]
    items = []
    for label, value, expansion, definition in facts:
        if len(items) >= count:
            break
        number = len(items) + 1
        if question_type == "essay":
            items.append(
                f"Question {number}:\n"
                f"Question: {_source_question(label, expansion, definition)}\n"
                f"Model Answer: {value.rstrip('.')}."
            )
        elif question_type == "true_false":
            alternatives = [
                other_value for other_label, other_value, other_expansion, _ in facts
                if expansion == other_expansion and _term_key(other_label) != _term_key(label)
                and _term_key(other_value) != _term_key(value)
                and SequenceMatcher(None, _term_key(other_value), _term_key(value)).ratio() < 0.85
            ]
            false = number % 2 == 0 and bool(alternatives)
            stated_value = alternatives[0] if false else value
            if expansion:
                statement = f"In the lecture, {label} stands for {stated_value}."
            else:
                statement = f'The lecture pairs "{label}" with "{stated_value}".'
            items.append(
                f"Question {number}:\nStatement: {statement}\n"
                f"Answer: {'False' if false else 'True'}\n"
                f'Explanation: The source pairs "{label}" with "{value}".'
            )
        else:
            # Four distinct, same-source labels. Exclude plausible aliases and
            # competing labels with near-identical descriptions.
            value_key = _term_key(value)
            key = _term_key(label)
            options = [label]
            for alternative, desc, _, _ in facts:
                alt_key = _term_key(alternative)
                if (
                    alt_key == key or alt_key in value_key
                    or alt_key in key or key in alt_key
                    or SequenceMatcher(None, value_key, _term_key(desc)).ratio() >= 0.85
                    or any(alt_key in _term_key(x) or _term_key(x) in alt_key for x in options)
                ):
                    continue
                options.append(alternative)
                if len(options) == 4:
                    break
            if len(options) != 4:
                continue
            seed = int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big")
            random.Random(seed).shuffle(options)
            letter = "ABCD"[options.index(label)]
            option_lines = "\n".join(f"{mark}. {opt}" for mark, opt in zip("ABCD", options))
            items.append(
                f'MCQ {number}\n\nQuestion: Which lecture topic is described as "{value}"?\n\n'
                f"{option_lines}\n\nCorrect Answer: {letter}. {label}\n\n"
                "SOURCE-BASED DRAFT - Teacher review required."
            )
    return items

def _generate_with_source(text, source_text, question_type, count):
    items = _extractive_questions(source_text, question_type, count)
    missing = count - len(items)
    if not missing:
        return "\n\n".join(items)

    # Preserve the validated fast items when the neural fallback fails or is slow.
    # FLAN's first model load itself cannot be interrupted by generate(max_time).
    deadline = _generation_deadline.set(monotonic() + 18)
    try:
        if question_type == "mcq":
            model_result = generate_multiple_mcqs(text, missing)
            pattern = r"(?m)^MCQ \d+"
        else:
            model_result = generate_ai_questions(text, question_type, missing)
            pattern = r"(?m)^Question \d+:"
        model_result = re.split(r"(?m)^Generation incomplete:", model_result, maxsplit=1)[0]
        if model_result.startswith("Generation failed:"):
            return _shortfall_summary(items, count, question_type, model_result.splitlines()[0])
        starts = list(re.finditer(pattern, model_result))
        known = set()
        for item in items:
            match = re.search(r"(?m)^(?:Question|Statement): (.+)$", item)
            if match:
                known.add(_term_key(match.group(1)))
        for i, group in enumerate(starts):
            item = model_result[group.start():starts[i + 1].start() if i + 1 < len(starts) else len(model_result)].strip()
            match = re.search(r"(?m)^(?:Question|Statement): (.+)$", item)
            if not match or _term_key(match.group(1)) in known or "Generation failed" in item:
                continue
            number = len(items) + 1
            prefix = f"MCQ {number}" if question_type == "mcq" else f"Question {number}:"
            items.append(re.sub(pattern, prefix, item, count=1))
            known.add(_term_key(match.group(1)))
    except (TimeoutError, OSError, ImportError, RuntimeError) as err:
        return _shortfall_summary(items, count, question_type, type(err).__name__)
    finally:
        _generation_deadline.reset(deadline)
    return _shortfall_summary(items, count, question_type)

def _shortfall_summary(items, count, question_type, detail=""):
    if len(items) == count:
        return "\n\n".join(items)
    label = {"mcq": "MCQ", "true_false": "true/false", "essay": "short-answer"}[question_type]
    summary = (
        f"Generation incomplete: {len(items)} of {count} requested {label} "
        "question(s) passed the available checks. No unverified items were added."
    )
    if detail:
        summary += f" Model fallback: {detail}."
    return "\n\n".join(items + [summary])

def generate_question_from_text(

    text,

    question_type="mcq",

    count=1,
    *,
    source_text=None,

):

    if not isinstance(text, str) or not text.strip():

        return "Generation failed: Empty lecture text."



    if (

        not isinstance(count, int)

        or isinstance(count, bool)

        or count < 1

        or count > 20

    ):

        return "Generation failed: Invalid question count."



    question_type = str(question_type).strip().lower()



    try:
        if source_text and question_type in ("mcq", "true_false", "essay"):
            return _generate_with_source(text, source_text, question_type, count)

        if question_type == "mcq":

            return generate_multiple_mcqs(

                text,

                count

            )



        if question_type in ("true_false", "essay"):

            return generate_ai_questions(

                text,

                question_type,

                count

            )



        return "Generation failed: Invalid question type."



    except Exception as error:

        return (

            "Generation failed: "

            f"{type(error).__name__}: {error}"

        )
