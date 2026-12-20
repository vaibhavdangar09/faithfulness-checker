"""Run without arguments to paste text, or supply reference and answer files."""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from core.facts import action, evaluate, linked_conditions, related
from core.paraphrases import paraphrase, requirements
from core.policy import PolicyIndex
from core.rules import compare, normalize
from core.signals import Features, Index, features


@dataclass(frozen=True)
class Passage:
    text: str
    start: int
    end: int
    normalized: str
    features: Features

    def citation(self):
        return {"text": self.text, "start": self.start, "end": self.end}


BREAK = re.compile(r"\n+|(?<=[.!?;])\s+")
VERB = r"(?:is|are|was|were|can|cannot|will|must|may|has|have|do|does)\b"
CLAUSE = re.compile(
    rf",?\s+(?:and|but)\s+(?=(?:[\w'-]+\s+){{1,5}}{VERB})", re.I
)
SCOPED = re.compile(r"\b(if|unless|except|only|when|until|although|either|neither|because)\b|[“\"]", re.I)


def spans(text, separator):
    start = 0
    for boundary in separator.finditer(text):
        preceding = text[start:boundary.start()]
        # Keep compound subjects ("A and B are ...") together.
        if separator is CLAUSE and not re.search(r"\b" + VERB, preceding, re.I):
            continue
        if separator is BREAK and boundary.group().startswith(" "):
            if re.search(r"\b(?:Mr|Ms|Dr|Mrs|e\.g|i\.e)\.$", preceding, re.I):
                continue
        yield start, preceding
        start = boundary.end()
    yield start, text[start:]


def passages(text):
    """Preserve offsets into the original string, not the normalized copy."""
    for start, sentence in spans(text, BREAK):
        if sentence.rstrip().endswith("?"):
            continue
        parts = [(0, sentence)] if SCOPED.search(sentence) else spans(sentence, CLAUSE)
        for offset, part in parts:
            raw = re.sub(r"^\s*(?:[-*•]\s+)?", "", part).rstrip()
            normalized = normalize(raw)
            tokens = re.findall(r"\w+", normalized)
            if not tokens or raw.endswith("?"):
                continue
            position = start + offset + part.index(raw)
            yield Passage(raw, position, position + len(raw), normalized, features(raw, normalized))


@dataclass
class Decision:
    verdict: str
    rule: str
    evidence: list[Passage]
    facts: tuple = ()
    obligations: tuple = ()


class Document(Index):
    def __init__(self, passages):
        super().__init__(passages)
        self.policy = PolicyIndex(passages)


def action_decision(reference, i, requested):
    source = action(reference[i].normalized)
    if not related(source, requested):
        return None
    following = reference[i + 1] if i + 1 < len(reference) else None
    linked = linked_conditions(source, following)
    required = source.conditions + linked
    evidence = [reference[i], following] if linked else [reference[i]]
    facts = evaluate(source, requested, required)
    verified = sum(fact["verdict"] == "supported" for fact in facts)
    if verified == len(facts):
        verdict = "supported"
    elif verified:
        verdict = "partially_supported"
    else:
        verdict = "uncertain"
    obligations = tuple((source.target, condition) for condition in required)
    return Decision(verdict, "scoped_action", evidence, tuple(facts), obligations)


def decide(claim, index, previous):
    # Never discard a contradictory passage just because it ranked lower.
    matches = {}
    policy = index.policy.verify(claim)
    if policy:
        result = Decision(*policy)
        matches[result.verdict] = result
    ranked = index.rank(claim.features)
    reference = index.passages
    requested = action(claim.normalized)
    # Prefer the most relevant proof, then inspect the rest for conflicts.
    ranked_set = set(ranked)
    remaining = [i for i in range(len(reference)) if i not in ranked_set]
    for i in ranked + remaining:
        passage = reference[i]
        decision = compare(passage.normalized, claim.normalized)
        scoped = action_decision(reference, i, requested) if requested else None
        if scoped and (not decision or decision[0] == "supported"):
            matches.setdefault(scoped.verdict, scoped)
        elif decision:
            verdict, rule = decision
            matches.setdefault(verdict, Decision(verdict, rule, [passage]))
        elif "supported" not in matches:
            proof = paraphrase(passage, claim.normalized, previous)
            if proof:
                matches["supported"] = Decision("supported", *proof)

    if "supported" in matches and "contradicted" in matches:
        evidence = matches["supported"].evidence + matches["contradicted"].evidence
        return Decision("uncertain", "conflicting_evidence", evidence)
    for verdict in ("contradicted", "supported", "partially_supported", "uncertain"):
        if verdict in matches:
            return matches[verdict]
    if ranked:
        return Decision("uncertain", "overlap_without_proof", [reference[ranked[0]]])
    return Decision("not_found", "no_matching_evidence", [])


def explain(claim, index, decision):
    signals = index.describe(claim.features, decision.evidence)
    rule = decision.rule
    if rule == "scoped_action":
        # In this grammar "may" grants permission, not speculation.
        signals["changes"] = [c for c in signals["changes"] if c != "hedge"]
        signals["negation_match"] = None  # Conditions are checked individually.
    if rule == "overlap_without_proof":
        if signals["missing_values"]:
            rule = "unmatched_value"
        elif signals["missing_entities"]:
            rule = "unmatched_entity"
        elif not signals["negation_match"]:
            rule = "possible_negation_change"
        elif signals["changes"]:
            rule = "possible_meaning_change"
    return {
        **claim.citation(), "verdict": decision.verdict, "rule": rule,
        "evidence": [item.citation() for item in decision.evidence],
        "facts": list(decision.facts), "signals": signals,
    }


def covered_conditions(item, decision, previous):
    """Keep each condition attached to the object it describes."""
    stated = {f["value"] for f in decision.facts
              if f["field"] == "condition" and f["verdict"] == "supported"}
    covered = {(target, part) for target, part in decision.obligations if part in stated}
    if decision.verdict == "supported":
        subject, parts = requirements(item.normalized)
        prior = action(previous) if previous else None
        if subject in {"they", "it"} and prior:
            subject = prior.target
        covered.update((subject, part) for part in parts)
    return covered


def completeness(assertions, required_facts, obligations, covered):
    """Merge inferred and caller-provided requirements without double counting."""
    answer = Document(assertions)
    inferred = [f"{target} must be {part}." for target, part in sorted(obligations)]
    required = {p.normalized: p for text in [*inferred, *required_facts] for p in passages(text)}
    satisfied = {f"{target} must be {part}" for target, part in covered}
    missing = []
    for key, fact in required.items():
        if key not in satisfied and decide(fact, answer, None).verdict != "supported":
            missing.append(fact.text)
    return {
        "completeness": (len(required) - len(missing)) / len(required) if required else None,
        "required_fact_count": len(required),
        "unverified_required_facts": missing,
    }


def summarize(claims):
    verdicts = ("supported", "partially_supported", "contradicted", "uncertain", "not_found")
    counts = dict.fromkeys(verdicts, 0)
    for claim in claims:
        counts[claim["verdict"]] += 1

    total = len(claims)
    supported = counts["supported"]
    atoms = [fact for claim in claims for fact in (claim["facts"] or [claim])]
    verified = sum(atom["verdict"] == "supported" for atom in atoms)
    return {
        "claims": claims,
        "counts": counts,
        "total_claims": total,
        "verified_fraction": supported / total if total else None,
        "verified_atoms": verified,
        "total_atoms": len(atoms),
        "faithfulness": verified / len(atoms) if atoms else None,
        "fully_verified": bool(total and supported == total),
        "mixed": 0 < supported < total or bool(counts["partially_supported"]),
    }


def check(reference: str, answer: str, required_facts=()) -> dict:
    sources = Document(list(passages(reference)))
    assertions = list(passages(answer))
    claims = []
    obligations = set()
    covered = set()
    previous = None
    for item in assertions:
        decision = decide(item, sources, previous)
        claims.append(explain(item, sources, decision))
        obligations.update(decision.obligations)
        covered.update(covered_conditions(item, decision, previous))
        previous = item.normalized if decision.verdict == "supported" else None

    return {
        **summarize(claims),
        **completeness(assertions, required_facts, obligations, covered),
    }


def report(result, *, brief=False):
    """Show all conclusions before the diagnostics, in the same claim order."""
    claims = []
    details = []
    for claim in result["claims"]:
        claims.append({
            "text": claim["text"],
            "label": claim["verdict"],
            "evidence": [span["text"] for span in claim["evidence"]],
        })
        if not brief:
            details.append({
                "rule": claim["rule"],
                "answer_span": [claim["start"], claim["end"]],
                "evidence_spans": [[s["start"], s["end"]] for s in claim["evidence"]],
                "facts": claim["facts"],
                "signals": claim["signals"],
            })
    output = {"claims": claims}
    if not brief:
        summary = {key: value for key, value in result.items() if key != "claims"}
        output["debug"] = {"summary": summary, "claims": details}
    return output


def prompt_text(label):
    print(f"Enter {label}: ", end="", flush=True, file=sys.stderr)
    return input()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, nargs="?")
    parser.add_argument("answer", type=Path, nargs="?")
    parser.add_argument("--require", action="append", default=[], help="Repeat for each required fact")
    parser.add_argument("--brief", action="store_true", help="Show only text, label and evidence")
    args = parser.parse_args()
    if args.reference and not args.answer:
        parser.error("Supply both files or neither to paste text.")
    try:
        if args.reference:
            reference = args.reference.read_text(encoding="utf-8")
            answer = args.answer.read_text(encoding="utf-8")
        else:
            reference = prompt_text("the reference text")
            answer = prompt_text("the AI answer")
    except EOFError:
        parser.error("Both reference text and AI answer are required.")
    except (OSError, UnicodeError) as error:
        parser.error(str(error))
    result = check(reference, answer, args.require)
    print(json.dumps(report(result, brief=args.brief), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
