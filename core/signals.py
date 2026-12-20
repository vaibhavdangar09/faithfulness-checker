"""Deterministic retrieval and diagnostics. Similarity is not entailment."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from nltk.stem.snowball import EnglishStemmer


STOP = set("a an the to is are was were of for in at by on and or not can must be".split())
NEGATIVE = {"never", "not", "no", "cannot", "without", "neither"}
HEDGES = set("may might could possibly probably sometimes typically usually likely".split())
QUANTIFIERS = set("some all every each any none few many most always only never".split())
OPPOSITES = (
    ("increase", "decrease"), ("approve", "reject"), ("open", "closed"),
    ("allowed", "prohibited"), ("enable", "disable"), ("accept", "deny"),
    ("available", "unavailable"), ("required", "optional"),
)
VALUE = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|october|"
    r"november|december) \d{1,2}(?:,? \d{4})?\b|"
    r"[$€£₹]?[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:[-–/:]\d+)*"
    r"(?:%| (?:business )?(?:days?|hours?|weeks?|months?|years?|kg|km|usd|eur)\b)?"
)
NAME = re.compile(r"\b[A-Z][\w'-]*(?: [A-Z][\w'-]*)*")


def entities(text):
    """High-precision candidates, not statistical named-entity recognition."""
    for match in NAME.finditer(text):
        name = match.group().removeprefix("The ")
        if name in {"I", "They", "It", "You", "We", "The", "A", "An"}:
            continue
        # Include possible names before a simple active verb ("Mira joined").
        active = re.match(r" [a-z]+(?:ed|s)\b", text[match.end():])
        if match.start() or name.isupper() or " " in name or active:
            yield name


# Snowball is rule-based and needs no corpus or model downloads.
_english = EnglishStemmer()


@lru_cache(maxsize=8192)
def stem(word):
    """Group inflections for retrieval only, never as proof of a claim."""
    return _english.stem(word) if word.isalpha() else word


OPPOSITE_STEMS = tuple((stem(a), stem(b)) for a, b in OPPOSITES)


@dataclass
class Features:
    words: list[str]
    terms: Counter
    names: set[str]
    values: set[str]


def features(text, normalized):
    words = re.findall(r"\w+", normalized)
    terms = Counter(stem(w) for w in words if w not in STOP)
    return Features(words, terms, set(entities(text)), set(VALUE.findall(text.lower())))


def fraction(expected, actual):
    return round(len(expected & actual) / len(expected), 4) if expected else None


def grams(words, size):
    return set(zip(*(words[i:] for i in range(size))))


def character_grams(terms):
    return {gram for term in terms for gram in grams(term, 3)}


def relevant(query, candidate):
    """A shared modifier alone does not establish a shared topic."""
    common = query.terms.keys() & candidate.terms.keys()
    if not common:
        return False
    # In "travel insurance is free", travel alone is not the subject.
    for i, word in enumerate(query.words):
        if word in {"is", "are", "was", "were"} and i:
            head = stem(query.words[i - 1])
            if head not in common and len(common) == 1 and i >= 2:
                return False
            break
    return True


class Index:
    def __init__(self, passages):
        self.passages = passages
        frequency = Counter()
        length = 0
        for passage in passages:
            terms = passage.features.terms
            frequency.update(terms.keys())
            length += terms.total()
        count = len(passages)
        self.average = length / max(count, 1) or 1
        self.idf = {
            term: math.log1p((count - hits + 0.5) / (hits + 0.5))
            for term, hits in frequency.items()
        }

    def bm25(self, query, passage):
        terms = passage.features.terms
        norm = 1.2 * (0.25 + 0.75 * terms.total() / self.average)
        return sum(
            self.idf[word] * terms[word] * 2.2 / (terms[word] + norm)
            for word in query.terms if word in terms
        )

    def rank(self, query):
        """Rank all relevant candidates; use ordered phrases to break ties."""
        candidates = []
        for i, passage in enumerate(self.passages):
            other = passage.features
            if relevant(query, other):
                shared = query.terms.keys() & other.terms.keys()
                key = (
                    self.bm25(query, passage),
                    sum(self.idf[t] for t in sorted(shared)),
                    len(grams(query.words, 3) & grams(other.words, 3)),
                    len(grams(query.words, 2) & grams(other.words, 2)),
                    len(character_grams(query.terms) & character_grams(other.terms)),
                )
                candidates.append((key, i))
        return [i for _, i in sorted(candidates, key=lambda pair: pair[0], reverse=True)]

    def describe(self, query, passages):
        score = max((self.bm25(query, item) for item in passages), default=0)
        result = diagnostics(query, [item.features for item in passages], score)
        unseen = math.log1p(2 * len(self.passages) + 1)
        weights = {term: self.idf.get(term, unseen) for term in query.terms}
        matched = sum(weight for term, weight in weights.items()
                      if any(term in p.features.terms for p in passages))
        result["idf_recall"] = round(matched / sum(weights.values()), 4) if weights else None
        return result


def diagnostics(query, evidence, score):
    """Measure coverage over cited passages, never join across their boundaries."""
    words = set().union(*(set(p.words) for p in evidence))
    terms = set().union(*(p.terms.keys() for p in evidence))
    values = set().union(*(p.values for p in evidence))
    missing_names = set()
    for name in query.names:
        tokens = tuple(re.findall(r"\w+", name.lower()))
        # A sentence-initial title-case noun may appear in the plural in evidence.
        initial_noun = tokens == (query.words[0],) and name.istitle() and not name.isupper()
        if initial_noun and any(w.endswith("s") and stem(w) == stem(tokens[0]) for w in words):
            continue
        if not any(tokens in grams(p.words, len(tokens)) for p in evidence):
            missing_names.add(name)
    claim_words = set(query.words)
    changes = []
    for group, label in [(HEDGES, "hedge"), (QUANTIFIERS, "quantifier")]:
        if words & group != claim_words & group:
            changes.append(label)
    if any((a in terms and b in query.terms) or (b in terms and a in query.terms)
           for a, b in OPPOSITE_STEMS):
        changes.append("antonym")
    return {
        "bm25": round(score, 4),
        "word_recall": fraction(claim_words - STOP, words),
        "stem_recall": fraction(set(query.terms), terms),
        "lemma_recall": fraction(set(query.terms), terms),  # Legacy JSON key
        "character_recall": fraction(character_grams(query.terms), character_grams(terms)),
        "entity_precision": fraction(query.names, query.names - missing_names),
        "missing_entities": sorted(missing_names),
        "missing_values": sorted(query.values - values),
        "negation_match": (bool(words & NEGATIVE) == bool(claim_words & NEGATIVE)
                           if evidence else None),
        "changes": changes,
        **{
            f"{size}gram_recall": fraction(
                grams(query.words, size), set().union(*(grams(p.words, size) for p in evidence))
            )
            for size in (2, 3)
        },
    }
