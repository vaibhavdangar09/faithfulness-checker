"""Compare complete assertions. None means the rules cannot decide."""

import re
from datetime import datetime
from decimal import Decimal

from .signals import OPPOSITES


def calendar_date(match):
    try:
        return datetime.strptime(match[0].replace(",", ""), "%B %d %Y").date().isoformat()
    except ValueError:
        return match[0]


UNITS = {"hrs": "hours", "hr": "hour", "mins": "minutes", "min": "minute",
         "kilograms": "kg", "kilogram": "kg", "kilometers": "km"}


def normalize(text: str) -> str:
    text = " ".join(text.lower().replace("’", "'").split()).rstrip(".!")
    for short, full in {
        "can't": "cannot", "won't": "will not", "isn't": "is not",
        "aren't": "are not", "doesn't": "does not", "don't": "do not",
        "wasn't": "was not", "weren't": "were not", "mustn't": "must not",
        "didn't": "did not",
    }.items():
        text = re.sub(rf"\b{short}\b", full, text)
    text = re.sub(r"\b[a-z]+ \d{1,2},? \d{4}\b", calendar_date, text)
    text = re.sub(r"(?<=\d) ([a-z]+)\b", lambda m: " " + UNITS.get(m[1], m[1]), text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return re.sub(r"\bwithin (?:a|one) (day|week|month|year|hour)\b", r"within 1 \1", text)


# Only rewrite the main verb of a simple assertion. Keep the actor and
# everything after the verb in order, including the object and qualifiers.
SUBJECT = r"(?P<actor>[\w'-]+(?: [\w'-]+){0,5}?)"
MODAL = re.compile(
    SUBJECT + r" (?P<verb>must not|must|(?:is|are) "
    r"(?:(?:not )?(?:allowed|permitted)|required|forbidden) to) "
    r"(?P<action>[a-z][\w'-]*(?: [\w'-]+)*)"
)
PERMISSION = re.compile(
    SUBJECT + r" (?:is|are) "
    r"((?:not )?(?:allowed|permitted)|forbidden|prohibited)"
    r"((?: (?:in|on|at|for|during|by|with) .+)?)"
)
COMPLEX = re.compile(
    r"\b(if|unless|except|only|when|until|although|but|and|or|that|"
    r"never|neither|nor|no|without|before|after|while|because)\b|[,;:\"“”]"
)


def modal_fact(text):
    permission = PERMISSION.fullmatch(text)
    if permission:
        actor, status, scope = permission.groups()
        mode = "permitted" if status in ("allowed", "permitted") else "forbidden"
        return actor, ("status", scope), mode

    match = MODAL.fullmatch(text)
    if not match:
        return None
    actor, verb, action = match.groups()
    if "not" in action.split() or "not" in actor.split():
        return None
    if verb == "must not" or "not " in verb or "forbidden" in verb:
        mode = "forbidden"
    elif verb == "must" or "required" in verb:
        mode = "required"
    else:
        mode = "permitted"
    return actor, ("action", action), mode


def third_person(root):
    if root == "have":
        return "has"
    if root.endswith(("s", "sh", "ch", "x", "z", "o")):
        return root + "es"
    if re.search(r"[^aeiou]y$", root):
        return root[:-1] + "ies"
    return root + "s"


def past_event(text):
    """Bind roles in simple past-tense clauses, preserving word order in nouns."""
    noun = r"((?:the |a |an )?[\w'-]+)"
    passive = re.fullmatch(noun + r" (?:was|were) ([a-z]+ed) by " + noun, text)
    if passive:
        target, verb, actor = passive.groups()
        return actor, verb, target
    active = re.fullmatch(noun + r" ([a-z]+ed) " + noun, text)
    return active.groups() if active else None


def compare_words(source, claim):
    event = past_event(source)
    if event and event == past_event(claim):
        return "supported", "same_actor_action_object"

    left, right = modal_fact(source), modal_fact(claim)
    if left and right and left[:2] == right[:2]:
        if left[2] == right[2]:
            return "supported", "equivalent_modality"
        if "forbidden" in (left[2], right[2]):
            return "contradicted", "opposite_permission"
        return None  # Permission is not an obligation.

    # Restrict antonym contradictions to a single changed predicate.
    left_state = re.fullmatch(r"([\w '-]+ (?:is|are|was|were)) (\w+)", source)
    right_state = re.fullmatch(r"([\w '-]+ (?:is|are|was|were)) (\w+)", claim)
    if left_state and right_state and left_state[1] == right_state[1]:
        pair = (left_state[2], right_state[2])
        if pair in OPPOSITES or pair[::-1] in OPPOSITES:
            return "contradicted", "opposite_state"

    for negative, positive in ((source, claim), (claim, source)):
        match = re.fullmatch(
            SUBJECT + r" (is|are|was|were|will|do|does|did|has|have) not (.+)",
            negative,
        )
        if match:
            actor, verb, rest = match.groups()
            if positive == f"{actor} {verb} {rest}":
                return "contradicted", "explicit_negation"
            if verb == "do" and positive == f"{actor} {rest}":
                return "contradicted", "explicit_negation"
            if verb == "does":
                root, _, obj = rest.partition(" ")
                if positive == f"{actor} {third_person(root)} {obj}".strip():
                    return "contradicted", "explicit_negation"
            if verb == "did":
                root, _, obj = rest.partition(" ")
                past = root + ("d" if root.endswith("e") else "ed")
                if positive == f"{actor} {past} {obj}".strip():
                    return "contradicted", "explicit_negation"
        if " cannot " in negative and negative.replace(" cannot ", " can ", 1) == positive:
            return "contradicted", "explicit_negation"
    return None


# A single number in a fixed grammatical frame. Never compare bare numbers
# from unrelated facts, or silently convert units or currency.
BOUND = re.compile(
    r"(.+? (?:is|are|takes|costs|weighs|lasts|within|opens at|starts at)) "
    r"(?:(at most|at least|exactly|up to) )?"
    r"([$€£₹]?)(\d+(?:\.\d+)?)(%|(?: [a-z]+){0,2})"
)


def interval(text):
    match = BOUND.fullmatch(text)
    if not match:
        return None
    frame, operator, currency, number, unit = match.groups()
    if re.search(r"\b(not|cannot|may|might|could|sometimes|approximately)\b", frame):
        return None
    if frame.endswith(" within") and operator:
        return None
    low = high = Decimal(number)
    if operator in ("at most", "up to") or frame.endswith(" within"):
        low = Decimal("-Infinity")
    elif operator == "at least":
        high = Decimal("Infinity")
    return (frame, currency, unit), low, high


TIMING = re.compile(
    r"(?:(?:your|the) )?(?P<subject>[a-z]+?)s? (?:are |is |will be |will )?"
    r"(?P<event>issued|shipped|sent|dispatched|processed|delivered|arrives?)"
    r"(?: ?to (?:the |your )?(?P<destination>[a-z ]+?))? "
    r"(?P<operator>in|within) (?P<start>\d+)(?:[-–](?P<end>\d+))? "
    r"(?P<unit>(?:business )?(?:day|hour|week|month))s?"
)


def time_bounds(match):
    start = int(match["start"])
    if match["end"]:
        return start, int(match["end"])
    return (0 if match["operator"] == "within" else start), start


def compare_timing(source, claim):
    """Only compare intervals for the same event, destination and unit."""
    left, right = TIMING.fullmatch(source), TIMING.fullmatch(claim)
    if not left or not right or left["subject"] != right["subject"]:
        return None
    if left["event"].removesuffix("s") != right["event"].removesuffix("s"):
        return "uncertain", "different_timing_events"
    if left["unit"] != right["unit"]:
        return None
    if right["destination"] and left["destination"] != right["destination"]:
        return None

    low, high = time_bounds(left)
    first, last = time_bounds(right)
    if low > high or first > last:
        return None
    if high < first or low > last:
        return "contradicted", "disjoint_event_times"
    if first <= low and high <= last:
        return "supported", "event_time_contained"
    return "uncertain", "overlapping_event_times"


def compare(source: str, claim: str):
    """Does normalized source imply normalized claim? Direction matters."""
    if source == claim:
        return "supported", "complete_match"
    if COMPLEX.search(source) or COMPLEX.search(claim):
        return None

    for rule in (compare_words, compare_timing):
        decision = rule(source, claim)
        if decision:
            return decision
    left, right = interval(source), interval(claim)
    if left and right and left[0] == right[0]:
        _, low, high = left
        _, requested_low, requested_high = right
        if requested_low <= low and high <= requested_high:
            return "supported", "range_contained"
        if high < requested_low or requested_high < low:
            return "contradicted", "disjoint_ranges"
    return None
