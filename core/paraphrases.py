"""Small English constructions with explicit bindings for actors and objects."""

import re


# In direct-address instructions, "you" is the general audience, not a
# restricted role such as a manager or a premium member.
AUDIENCE = {"customers", "users", "visitors", "guests", "readers", "participants"}
PERMISSION = re.compile(
    r"(?P<actor>\w+) (?:may|can|are permitted to|are allowed to) "
    r"(?P<verb>[a-z]+) (?:(?P<modifier>[a-z]+) )?(?P<object>[a-z]+?)"
    r"(?P<scope> within \d+ (?:business )?(?:days?|hours?|weeks?|months?|years?)"
    r"(?: of [a-z]+)?)?"
)
REQUIREMENT = re.compile(r"(\w+) (?:must be|are required to be) (.+)")
DESTINATION = re.compile(
    r"(?:the )?(\w+) (?:are|is) (?:issued|sent|returned|delivered) ?to "
    r"(?:the |your )?([\w -]+?)"
    r"(?: within \d+(?:[-–]\d+)? (?:business )?(?:days?|hours?|weeks?))?"
)
ARRIVAL = re.compile(
    r"(?:the )?(\w+) (?:go|goes|comes?|is sent|are sent|is returned|are returned)"
    r"(?: back)? to (?:the |your )?([\w -]+)"
)
UNSAFE = re.compile(
    r"\b(not|no|never|unless|only|if|except|without|but|or|until|when|"
    r"some|all|any|always|sometimes|either|neither|before|after|provided)\b|[,;:\"]"
)


def requirements(text):
    match = REQUIREMENT.fullmatch(text)
    if not match or UNSAFE.search(text):
        return None, []
    parts = match[2].replace("in the ", "in ").split(" and ")
    return match[1], parts


def permission(text):
    if UNSAFE.search(text):
        return None
    return PERMISSION.fullmatch(text)


def paraphrase(source, claim, previous):
    text = source.normalized
    if UNSAFE.search(text) or UNSAFE.search(claim):
        return None

    subject, parts = requirements(text)
    actor, requested = requirements(claim)
    if subject and actor:
        if actor in {"they", "it"}:
            prior = permission(previous) if previous else None
            if not prior:
                return None
            actor = prior["object"]
        if actor == subject and all(part in parts for part in requested):
            return "required_property", [source]

    left = DESTINATION.fullmatch(text)
    right = ARRIVAL.fullmatch(claim)
    if left and right and left[2] == right[2] and " and " not in text:
        if left[1] in {right[1], right[1] + "s"}:
            return "same_destination", [source]

    return None
