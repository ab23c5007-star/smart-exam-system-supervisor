
import re
import nltk

from nltk.stem import PorterStemmer, WordNetLemmatizer


# Initialize NLP tools
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


# Tokenization
def tokenize_text(text):
    if not text:
        return []

    return re.findall(
        r"[A-Za-z]+(?:'[A-Za-z]+)?",
        text.lower()
    )


# Stemming
def stem_tokens(tokens):
    return [stemmer.stem(token) for token in tokens]


def stem_text(text):
    return stem_tokens(tokenize_text(text))


# POS Tagging for Lemmatization
def get_wordnet_pos(tag):
    if tag.startswith("J"):
        return "a"
    if tag.startswith("V"):
        return "v"
    if tag.startswith("R"):
        return "r"
    return "n"


# Lemmatization
def lemmatize_tokens(tokens):
    tagged_words = nltk.pos_tag(tokens)

    return [
        lemmatizer.lemmatize(
            word,
            get_wordnet_pos(tag)
        )
        for word, tag in tagged_words
    ]


def lemmatize_text(text):
    return lemmatize_tokens(tokenize_text(text))


# Prepare words for lexical search
def preprocess_for_search(text):
    tokens = tokenize_text(text)

    stems = stem_tokens(tokens)
    lemmas = lemmatize_tokens(tokens)

    return list(dict.fromkeys(stems + lemmas))
