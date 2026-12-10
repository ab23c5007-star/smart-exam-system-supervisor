
import math
import re
from collections import Counter

import chromadb
from django.conf import settings
from sentence_transformers import SentenceTransformer

from .nlp_preprocessing import (
    tokenize_text,
    stem_tokens,
    lemmatize_tokens,
)


# ---------------------------------
# Load Embedding Model
# ---------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------------------------
# ChromaDB Setup
# ---------------------------------

CHROMA_PATH = settings.BASE_DIR / "chroma_db"

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_or_create_collection(
    name="course_materials"
)


# ---------------------------------
# English Stop Words
# ---------------------------------

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but",
    "is", "am", "are", "was", "were", "be",
    "been", "being", "do", "does", "did",
    "have", "has", "had", "can", "could",
    "will", "would", "should", "may", "might",
    "must", "how", "what", "when", "where",
    "why", "which", "who", "whom", "this",
    "that", "these", "those", "it", "its",
    "we", "you", "they", "he", "she", "i",
    "me", "my", "our", "your", "their",
    "of", "to", "in", "on", "at", "by",
    "for", "from", "with", "about", "as",
    "into", "through", "during", "after",
    "before", "between", "each", "per",
    "there", "here", "then", "than",
    "many", "much",
}


# ---------------------------------
# Prepare Search Terms
# ---------------------------------

def get_search_terms(text):

    if not text:
        return []

    tokens = tokenize_text(text)

    tokens = [
        token
        for token in tokens
        if token not in STOP_WORDS
    ]

    if not tokens:
        return []

    terms = []

    # Original tokens
    terms.extend(tokens)

    # Stemming
    terms.extend(
        stem_tokens(tokens)
    )

    # Lemmatization
    try:
        terms.extend(
            lemmatize_tokens(tokens)
        )
    except LookupError:
        pass

    # Remove duplicates and stop words
    unique_terms = list(
        dict.fromkeys(
            term
            for term in terms
            if term and term not in STOP_WORDS
        )
    )

    return unique_terms


# ---------------------------------
# BM25 Search
# ---------------------------------

def bm25_search(
    question,
    documents,
    ids,
    k1=1.5,
    b=0.75
):

    if not question or not documents or not ids:
        return []

    query_terms = get_search_terms(question)

    if not query_terms:
        return []

    tokenized_documents = [
        get_search_terms(document)
        for document in documents
    ]

    document_count = len(tokenized_documents)

    if document_count == 0:
        return []

    document_lengths = [
        len(terms)
        for terms in tokenized_documents
    ]

    average_length = (
        sum(document_lengths) / document_count
    )

    if average_length == 0:
        average_length = 1

    # Document Frequency
    document_frequency = Counter()

    for terms in tokenized_documents:
        document_frequency.update(set(terms))

    ranked_results = []

    # Calculate BM25 score
    for doc_id, terms, doc_length in zip(
        ids,
        tokenized_documents,
        document_lengths
    ):

        term_frequencies = Counter(terms)

        score = 0.0

        for term in query_terms:

            frequency = term_frequencies.get(
                term,
                0
            )

            if frequency == 0:
                continue

            df = document_frequency[term]

            idf = math.log(
                1
                + (
                    document_count - df + 0.5
                ) / (
                    df + 0.5
                )
            )

            denominator = frequency + k1 * (
                1 - b
                + b * doc_length / average_length
            )

            score += idf * (
                frequency * (k1 + 1)
            ) / denominator

        ranked_results.append(
            (doc_id, score)
        )

    ranked_results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return ranked_results


# ---------------------------------
# Save Chunks in ChromaDB
# ---------------------------------

def delete_material_chunks(material_id):
    """Clear only the index entries for one course material."""
    collection.delete(where={"material_id": int(material_id)})


def save_chunks(material, chunks):

    if not chunks:
        return 0

    # Keep original non-empty text
    chunks = [
        chunk.strip()
        for chunk in chunks
        if chunk and chunk.strip()
    ]

    if not chunks:
        return 0

    # Create IDs
    ids = [
        f"material_{material.id}_chunk_{index}"
        for index in range(len(chunks))
    ]

    # Create metadata
    metadatas = []

    for index in range(len(chunks)):

        metadata = {
            "material_id": int(material.id),
            "chunk_index": index,
        }

        teacher_id = getattr(
            material,
            "teacher_id",
            None
        )

        if teacher_id is not None:
            metadata["teacher_id"] = int(teacher_id)

        metadatas.append(metadata)

    # Embeddings use ORIGINAL text
    embeddings = model.encode(
        chunks,
        convert_to_numpy=True
    ).tolist()

    # Delete previous chunks for this material
    delete_material_chunks(material.id)

    # Store original documents and embeddings
    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return len(chunks)


# ---------------------------------
# Hybrid Search
# ---------------------------------

def search_chunks(
    material,
    question,
    n_results=3
):

    if not question or not question.strip():
        return []

    if n_results <= 0:
        return []

    # Search inside selected material
    where_filter = {
        "material_id": int(material.id)
    }

    # Get stored documents
    stored_data = collection.get(
        where=where_filter,
        include=["documents"]
    )

    documents = stored_data.get(
        "documents",
        []
    )

    ids = stored_data.get(
        "ids",
        []
    )

    if not documents or not ids:
        return []

    # ---------------------------------
    # 1. Semantic Search
    # ---------------------------------

    question_embedding = model.encode(
        question,
        convert_to_numpy=True
    ).tolist()

    semantic_count = min(
        max(n_results * 5, n_results),
        len(ids)
    )

    semantic_results = collection.query(
        query_embeddings=[
            question_embedding
        ],
        n_results=semantic_count,
        where=where_filter,
        include=["documents"]
    )

    semantic_ids = (
        semantic_results.get("ids", [[]])[0]
    )

    # ---------------------------------
    # 2. BM25 Lexical Search
    # ---------------------------------

    lexical_results = bm25_search(
        question,
        documents,
        ids
    )

    lexical_results = [
        item
        for item in lexical_results
        if item[1] > 0
    ]

    # ---------------------------------
    # 3. Weighted Reciprocal Rank Fusion
    # ---------------------------------

    combined_scores = {}

    rrf_constant = 60

    semantic_weight = 1.0
    bm25_weight = 2.0

    # Semantic ranking
    for rank, doc_id in enumerate(
        semantic_ids,
        start=1
    ):

        combined_scores[doc_id] = (
            combined_scores.get(doc_id, 0)
            + semantic_weight / (
                rrf_constant + rank
            )
        )

    # BM25 ranking
    for rank, (doc_id, score) in enumerate(
        lexical_results,
        start=1
    ):

        combined_scores[doc_id] = (
            combined_scores.get(doc_id, 0)
            + bm25_weight / (
                rrf_constant + rank
            )
        )

    # ---------------------------------
    # 4. Acronym-Aware Ranking
    # ---------------------------------

    acronyms = re.findall(
        r"\b[A-Z][A-Z0-9]{1,9}\b",
        question
    )

    asks_for_expansion = bool(
        re.search(
            r"\b(stand for|stands for|full form|meaning)\b",
            question,
            re.IGNORECASE
        )
    )

    acronym_match_ids = set()
    acronym_definition_ids = set()

    for doc_id, document in zip(ids, documents):

        for acronym in acronyms:

            escaped_acronym = re.escape(acronym)

            acronym_pattern = (
                rf"\b{escaped_acronym}\b"
            )

            # Check whether the acronym exists
            if not re.search(
                acronym_pattern,
                document,
                re.IGNORECASE
            ):
                continue

            acronym_match_ids.add(doc_id)

            # Pattern 1:
            # BSBI: Blocked Sort-Based Indexing
            # BSBI = Blocked Sort-Based Indexing
            # BSBI stands for ...

            definition_pattern = (
                acronym_pattern
                + r"\s*(?::|=|-|stands?\s+for)\s*[A-Za-z]"
            )

            has_definition = bool(
                re.search(
                    definition_pattern,
                    document,
                    re.IGNORECASE
                )
            )

            # Pattern 2:
            # Blocked Sort-Based Indexing (BSBI)

            reverse_definition_pattern = (
                r"\b[A-Z][A-Za-z-]*"
                r"(?:\s+[A-Za-z][A-Za-z-]*){1,8}"
                + rf"\s+\(\s*{escaped_acronym}\s*\)"
            )

            if re.search(
                reverse_definition_pattern,
                document,
                re.IGNORECASE
            ):
                has_definition = True

            if has_definition:
                acronym_definition_ids.add(doc_id)

    # ---------------------------------
    # 5. Sort Final Results
    # ---------------------------------

    if asks_for_expansion and acronyms:

        ranked_ids = sorted(
            combined_scores,
            key=lambda doc_id: (
                doc_id in acronym_definition_ids,
                doc_id in acronym_match_ids,
                combined_scores[doc_id],
            ),
            reverse=True
        )

    else:

        ranked_ids = sorted(
            combined_scores,
            key=lambda doc_id: (
                combined_scores[doc_id],
                doc_id in acronym_match_ids,
            ),
            reverse=True
        )

    # Map IDs to original documents
    documents_by_id = dict(
        zip(ids, documents)
    )

    final_results = [
        documents_by_id[doc_id]
        for doc_id in ranked_ids[:n_results]
        if doc_id in documents_by_id
    ]

    return final_results
