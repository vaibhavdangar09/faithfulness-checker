"""Compare benefits, availability limits and fees using document-local facts."""

import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class Constraint:
    operator: str
    amount: Decimal
    unit: str

    def __str__(self):
        value = f"{self.amount}%" if self.unit == "%" else f"{self.unit}{self.amount}"
        return f"{self.operator} {value}"


OPERATORS = {
    "above": ">", "over": ">", "more than": ">",
    "below": "<", "under": "<", "less than": "<",
    "at least": ">=", "at most": "<=", "up to": "<=", "upto": "<=",
    "not exceeding": "<=",
}
AMOUNT = r"(?:[$€£₹]\d+(?:\.\d+)?|\d+(?:\.\d+)?%?)"
LIMIT = rf"(?P<operator>{'|'.join(OPERATORS)}) (?P<amount>{AMOUNT})"
PHRASE = r"[\w-]+(?: [\w-]+)*"
OFFER = re.compile(
    rf"(?P<scope>{PHRASE}) {LIMIT} "
    rf"(?:qualify for|are eligible for|get|receive) free (?P<benefit>{PHRASE})"
)
FREE = re.compile(rf"(?P<benefit>{PHRASE}) (?:is|are) free {LIMIT}")
AVAILABLE = re.compile(
    rf"(?P<service>{PHRASE}) is available(?: for (?P<scope>{PHRASE}))? {LIMIT}"
    rf"(?: with (?:a |an )?(?P<fee>{AMOUNT}) (?:(?P<kind>\w+) )?fee)?"
)
FEE = re.compile(
    rf"(?P<subject>{PHRASE}) (?:carry|carries|have|has|incur|incurs) "
    rf"(?:a |an )?(?:(?P<kind>\w+) )?fee of (?P<fee>{AMOUNT})"
)
QUALIFIER = re.compile(
    r"\b(not|never|only|unless|if|except|pending|subject to|guaranteed|automatically|"
    r"some|any|all|every|may|might|or|and|without)\b"
)


def quantity(value, operator="="):
    unit = value.strip("0123456789.")
    return Constraint(operator, Decimal(value.strip("$€£₹%")), unit)


def limit(match):
    return quantity(match["amount"], OPERATORS[match["operator"]])


def parse(text):
    """Keep restrictions attached. Do not extract facts from a substring."""
    if QUALIFIER.search(text.replace("not exceeding", "at most")):
        return None
    for pattern in (OFFER, FREE, AVAILABLE, FEE):
        match = pattern.fullmatch(text)
        if match:
            return match
    return None


def compatible_scope(requested, source):
    """Never infer a population or a restricted subset from a bare threshold."""
    if requested == source:
        return True
    generic_units = {"orders", "purchases", "transactions", "scores", "transfers",
                     "bookings", "payments", "deposits", "requests", "tickets"}
    return requested is None and source in generic_units


def abbreviation_map(passages, services):
    """Expand uppercase initials only when one document phrase fits."""
    codes = {code.lower() for p in passages for code in re.findall(r"\b[A-Z]{2,8}\b", p.text)}
    candidates = defaultdict(set)
    for passage in passages:
        words = re.findall(r"[a-z]+", passage.normalized)
        for size in {len(code) for code in codes}:
            for start in range(len(words) - size + 1):
                phrase = words[start:start + size]
                initials = "".join(word[0] for word in phrase)
                if initials in codes:
                    candidates[initials].add(" ".join(phrase))
    aliases = {}
    for code, options in candidates.items():
        if len(options) == 1:
            phrase = next(iter(options))
            if phrase in services:
                aliases[code] = phrase
    return aliases


def atom(field, value, verdict):
    return {"field": field, "value": str(value), "verdict": verdict}


def compare_fee(requested, fees):
    amounts = {quantity(m["fee"]) for m, _ in fees}
    if len(amounts) != 1:
        return "uncertain"
    actual = amounts.pop()
    if actual.unit != requested.unit:
        return "uncertain"
    return "supported" if actual == requested else "contradicted"


class PolicyIndex:
    """Store the original passages alongside facts, independent of their order."""

    def __init__(self, passages):
        self.benefits = defaultdict(list)
        self.services = defaultdict(list)
        self.fees = defaultdict(list)
        for passage in passages:
            match = parse(passage.normalized)
            if not match:
                continue
            if match.re in (OFFER, FREE):
                scope = match.groupdict().get("scope")
                self.benefits[match["benefit"]].append((scope, limit(match), passage))
            elif match.re is AVAILABLE:
                self.services[match["service"]].append((match, passage))
            else:
                self.fees[match["subject"]].append((match, passage))
        self.aliases = abbreviation_map(passages, self.services.keys())

    def verify(self, claim):
        match = parse(claim.normalized)
        if not match:
            return None
        if match.re in (OFFER, FREE):
            return self.check_benefit(match)
        if match.re is AVAILABLE:
            return self.check_availability(match)
        return None

    def check_benefit(self, claim):
        scope = claim.groupdict().get("scope")
        offers = self.benefits.get(claim["benefit"], [])
        # A shortened restatement must not erase a restriction like "premium orders".
        if not scope and len({subject for subject, _, _ in offers}) > 1:
            return None
        for subject, threshold, passage in offers:
            if not compatible_scope(scope, subject):
                continue
            if threshold == limit(claim):
                return "supported", "same_conditional_benefit", [passage], ()
        return None

    def check_availability(self, claim):
        service = self.aliases.get(claim["service"], claim["service"])
        candidates = self.services.get(service, [])
        if not claim["scope"] and len({m["scope"] for m, _ in candidates}) > 1:
            return None
        for source, passage in candidates:
            scope = source["scope"]
            if not compatible_scope(claim["scope"], scope):
                continue
            if limit(source) != limit(claim):
                continue
            facts = [atom("availability_limit", limit(source), "supported")]
            evidence = [passage]
            if not claim["fee"]:
                return "supported", "same_availability", evidence, tuple(facts)

            fees = self.related_fees(service, scope, claim["kind"])
            if source["fee"] and claim["kind"] in (None, source["kind"]):
                fees.append((source, passage))
            requested = quantity(claim["fee"])
            verdict = compare_fee(requested, fees)
            facts.append(atom("fee", requested, verdict))
            evidence.extend(p for _, p in fees if p is not passage)
            label = "supported" if verdict == "supported" else "partially_supported"
            return label, "availability_and_fee", evidence, tuple(facts)
        return None

    def related_fees(self, service, scope, kind):
        """Join on service AND scope, never on a matching amount alone."""
        names = [service] + [code for code, full in self.aliases.items() if full == service]
        fees = []
        for name in names:
            subject = f"{name} {scope}" if scope else name
            for fee, passage in self.fees.get(subject, []):
                if kind is None or fee["kind"] == kind:
                    fees.append((fee, passage))
        return fees
