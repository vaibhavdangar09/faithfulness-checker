"""Extract scoped actions. Unknown grammar is left to the literal checker."""

import re
from dataclasses import dataclass

from .paraphrases import AUDIENCE, permission, requirements


@dataclass(frozen=True)
class Action:
    actor: str
    verb: str
    target: str
    deadline: str = ""
    outcome: str = ""
    conditions: tuple[str, ...] = ()
    conditional: bool = False


BENEFIT = re.compile(
    r" for (?:a|an) ((?:full |partial )?(?:refund|reimbursement|credit|reward|exchange))$"
)
PASSIVE = re.compile(
    r"(?:([a-z]+) )?([a-z]+)s are (?:accepted|permitted|allowed)"
    r"( within \d+ (?:business )?\w+(?: of \w+)?)?"
)
PASSIVE_PERMISSION = re.compile(
    r"([a-z]+) (?:can|may) be ([a-z]+ed|sent|taken|written)"
    r"( within \d+ (?:business )?(?:days?|hours?|weeks?|months?|years?)(?: of \w+)?)?"
)
CONDITIONAL = re.compile(
    r"if you (.+?), you ?(?:get|receive) (.+?)(?:,? (?:as long as|provided that) (.+))?"
)


def property_name(text):
    text = re.sub(r"^(?:it|they) (?:is|are|has been|have been) ", "", text)
    text = re.sub(r"^(?:it|they) (?:has|have) not been ", "not ", text)
    text = text.replace("in the ", "in ")
    # Only known complementary adjectives, never strip arbitrary "un-" prefixes.
    if text in {"not used", "not opened", "not signed", "not damaged", "not encrypted"}:
        return "un" + text[4:]
    return text


def base_verb(participle):
    irregular = {"sent": "send", "taken": "take", "written": "write"}
    if participle in irregular:
        return irregular[participle]
    if participle.endswith("ied"):
        return participle[:-3] + "y"
    stem = participle[:-2]
    if stem.endswith(("tt", "pp", "nn")):
        return stem[:-1]
    if stem.endswith(("v", "iz", "at", "us", "iv", "as", "os")):
        return stem + "e"
    return stem


def action(text):
    modal = PASSIVE_PERMISSION.fullmatch(text)
    if modal:
        target, participle, deadline = modal.groups()
        return Action("you", base_verb(participle), target, (deadline or "").strip())

    passive = PASSIVE.fullmatch(text)
    if passive:
        target, verb, deadline = passive.groups()
        if target in {"all", "some", "any", "no", "only", "unlimited"}:
            return None
        return Action("you", verb, target or "", (deadline or "").strip())

    conditional = CONDITIONAL.fullmatch(text)
    conditions = ()
    outcome = ""
    if conditional:
        event, outcome, condition = conditional.groups()
        event = re.sub(r"^send (.+?) back\b", r"return \1", event)
        event = re.sub(r"\bof (?:it arriving|arrival)$", "of delivery", event)
        text = "you can " + event
        if outcome == "all your money back":
            outcome = "full refund"
        outcome = outcome.removeprefix("a ").removeprefix("an ")
        if condition:
            conditions = tuple(property_name(p) for p in condition.split(" and "))
    else:
        benefit = BENEFIT.search(text)
        if benefit:
            outcome = benefit[1]
            text = text[:benefit.start()]

    match = permission(text)
    if not match or match["verb"] in {"be", "have", "get", "seem", "become"}:
        return None
    if match["modifier"]:
        conditions += (match["modifier"],)
    return Action(match["actor"], match["verb"], match["object"],
                  (match["scope"] or "").strip(), outcome, conditions, bool(conditional))


def related(source, claim):
    if not source or not claim or source.conditional or source.verb != claim.verb:
        return False
    if claim.actor != source.actor and not (claim.actor == "you" and source.actor in AUDIENCE):
        return False
    if not claim.target or claim.target == "something":
        # An abstract action cannot silently generalize a restricted class.
        return source.target in {"", "items", "files", "documents", "requests", "forms"}
    return source.target in {claim.target, claim.target + "s"}


def linked_conditions(source, following):
    """Only attach the adjacent obligation when its subject matches the object."""
    if following:
        subject, parts = requirements(following.normalized)
        if subject == source.target:
            return tuple(property_name(part) for part in parts)
    return ()


def evaluate(source, claim, required):
    """Compare individual assertions without treating missing details as false."""
    facts = []

    def add(field, value, verified):
        facts.append({"field": field, "value": value,
                      "verdict": "supported" if verified else "uncertain"})

    # An inline restriction belongs to the permission itself. Removing
    # "encrypted" from "upload encrypted files" would broaden the claim.
    scoped = set(source.conditions).issubset(claim.conditions)
    add("action", f"{claim.verb} {claim.target}".strip(), scoped)
    if claim.deadline or source.deadline:
        add("deadline", claim.deadline or "unspecified", claim.deadline == source.deadline)
    if claim.outcome:
        add("outcome", claim.outcome, claim.outcome == source.outcome)
    for condition in claim.conditions:
        add("condition", condition, condition in required)
    if claim.conditional and set(required) - set(claim.conditions):
        add("sufficient_conditions", "all eligibility conditions stated", False)
    return facts
