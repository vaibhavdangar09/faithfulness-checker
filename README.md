# Local faithfulness checker

Check an AI answer against an English reference document, claim by claim.
The Python CLI returns a verdict and quotes the relevant passages. It runs
locally and flags uncertain claims for review.

## Quick start

Uses Python and NLTK's English Snowball stemmer. No trained model, corpus
download, or API is needed. To set up a fresh checkout:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In a new terminal, activate the environment again or run `.venv/bin/python checker.py`.
Run `python3 checker.py` and press Enter after each input, or pass two UTF-8
files, reference first, for multiline input. The CLI prints JSON.
The first section lists `text`, `label`, and `evidence` (verbatim passages)
for every claim. `debug` follows with scores, offsets, and reasoning in the
same order. Use `--brief` to omit the debug section.

```sh
python3 checker.py --brief
python3 checker.py reference.txt answer.txt
python3 checker.py reference.txt answer.txt --require "The archive is public."
python3 -m unittest -v
```

## Example: spotting an unsupported claim

Run `python3 checker.py --brief`. Enter `Photos are permitted.` as the
reference and `Photos are allowed. Parking is free.` as the answer.

```json
{
  "claims": [
    {
      "text": "Photos are allowed.",
      "label": "supported",
      "evidence": ["Photos are permitted."]
    },
    {
      "text": "Parking is free.",
      "label": "not_found",
      "evidence": []
    }
  ]
}
```

`not_found` means the reference says nothing about parking. It does not
mean that parking costs money.

## Python usage

Pass the same strings directly to `check`:

```python
from checker import check, report

result = check("Photos are permitted.", "Photos are allowed. Parking is free.")
print(result["verified_fraction"])  # 0.5
print(report(result, brief=True))   # same structure as the compact CLI
```

## Project structure

- [checker.py](checker.py) exposes the Python API and CLI.
- [core/](core/) contains the extraction, retrieval and verification modules.
- [tests/](tests/) contains the regression suite. Run `python -m unittest` from the repository root.

[examples/examples.json](examples/examples.json) contains three support scenarios: insurance receipts, hotel
check-in and workspace exports. The main answers are regression examples,
not an independent accuracy benchmark. `known_gaps` preserves additional
claims the checker returned as `uncertain` on the first run, alongside their
intended labels. They are not counted as passing assertions.

## How the six stages work

1. `core/rules.py` normalizes contractions, selected units, thousands separators and
   English month-day-year dates. A month is not treated as exactly 30 days.
2. `checker.py` splits sentences and some clauses. `core/facts.py` extracts an actor,
   action, object, deadline, outcome and conditions for recognized constructions.
   Other claims remain one assertion each.
3. `core/signals.py` ranks passages by BM25. IDF coverage and word and character
   n-grams break ties. A shared modifier alone (travel vs travel insurance)
   is weak evidence. All passages are still checked for direct proofs and conflicts.
4. `core/rules.py` compares roles, negation, permissions, states and numeric intervals.
   `core/facts.py` checks each component against the same action and its linked conditions.
   `core/policy.py` indexes benefits, availability limits and fees across the document.
5. `checker.py` assigns a verdict, citing the original evidence. `facts` lists
   component verdicts when available. An empty list means the whole claim was judged.
6. `checker.py` scores whole claims, individual facts and omissions separately.

`core/paraphrases.py` handles a few additional constructions. For example,
“Users may upload files. Files must be encrypted and in ZIP format.” supports
“You can upload encrypted files. They must be in the ZIP format.” The first
claim cites both sentences. The second binds “They” to the object of the
previous verified permission. This assumes direct-address instructions for a
general audience. A separate rule checks destinations without requiring the
answer to repeat a delivery time.

## Combining evidence

“Instant bank transfer is available for transfers up to $200” and “IBT transfers
carry a processing fee of $3” can jointly support “Instant bank transfer is
available up to $200 with a $3 fee.” The two passages need not be adjacent.
The checker uses initials only when the reference contains the uppercase
abbreviation and a unique matching phrase naming a recognized service.
It checks the service and transaction scope before comparing amounts. If
the limit matches but the fee is missing or disputed, the claim is
`partially_supported`. The fee's own verdict appears in `debug.claims`.

The benefit rule compares the benefit, operator, amount and unit. For example,
“Scores above 80% qualify for free tutoring” can support “Tutoring is free
over 80%”, but not “Tutoring is free at least 80%”. A small allowlist of
generic measurement subjects permits implicit scope; multiple candidate
subjects or restricted groups require explicit wording. These are limited
English grammar rules, not general acronym or entity resolution.

## How to read a result

- `supported`: a complete match or a rule establishes the claim.
- `partially_supported`: some but not all extracted components are established.
- `contradicted`: a rule finds a direct conflict, such as opposite permissions.
- `uncertain`: conflicting evidence, or shared words without proof. The nearest
  passage is a review suggestion, not proof.
- `not_found`: no rule matched and no sufficiently relevant candidate was found.
  This does not mean false.

`rule` names the deciding check. `start` and `end` are Python string offsets
(end excluded) in the answer for claims, or in the reference for evidence.

- `verified_fraction`: fully supported claims / all claims.
- `faithfulness`: `verified_atoms / total_atoms`. A deadline and an action
  count separately when extracted. Unparsed claims count once. This is a
  rule-based coverage score, not a probability or a measure of real-world truth.
- `completeness`: covered requirements / identified requirements. Repeat
  `--require` for explicit requirements. The checker also infers simple inline
  restrictions and adjacent "must be" clauses about the same object.
  `null` means no requirements were identified, not that nothing is missing.

For example, one supported action with a matching deadline plus two invented
claims gives 1/3 verified claims and 2/4 verified atoms. `fully_verified`
concerns stated claims only; always inspect `unverified_required_facts` too.
An explicit conditional promise can imply that the stated conditions suffice.
That implication remains uncertain if a necessary condition is missing.

## Evidence signals

`core/signals.py` uses BM25 with passage-level inverse document frequency (IDF)
to select a review passage when no rule decides. It does not discard lower
ranked passages before checking for contradictions. BM25 is not a probability.

Each claim includes `signals` computed against its cited evidence:

- Unique content-word recall and `stem_recall` using Snowball stems. The old
  `lemma_recall` key is an alias for compatibility. Stemming groups related
  forms for retrieval; it neither resolves irregular forms reliably nor proves meaning.
- Candidate name precision and missing names, using capitalization rather
  than trained NER. A surname can match within a longer name.
- Unmatched numbers, amounts, ranges and common date formats. A missing
  literal can still be consistent with a numeric bound.
- Presence of negation on both sides, plus hedge, quantifier and antonym
  changes. These are review hints; “may” can express permission or uncertainty.
- Bigram and trigram recall to expose changes in word order.

Ratios are `null` when no corresponding claim features exist. No weighted
similarity threshold grants support: reversed actors can share every word.
Signal mismatches help explain uncertain verdicts, not prove contradictions.

## Limits

Passive permissions are matched against the action, object, audience and deadline.
Generic threshold-based “get free …” is interpreted as an entitlement, not proof
of actual receipt. The benefit, currency, amount and comparison must match.
For the same event, `5–7 days` is treated as an inclusive range; `within 7 days`
is just an upper bound. Issuance, dispatch and arrival are distinct events.

Designed for short documents with standalone assertions. Runtime scales with
the product of claim and reference passage counts. Prefer one fact per line.
Questions ending in `?` are skipped. Headings, quotations, pronouns, wrapped
lines, shared conditions and complex conjunctions can cause incorrect splits
or false support. Case folding can conflate names or units that differ by case.
The checker cannot generally resolve synonyms, indirect implications, or facts
spread across sentences beyond the explicit patterns above. A shared object
does not guarantee shared context. Numerical comparisons assume one fixed quantity in
the same context. A repeated false assertion can match the reference: this
checks support, not real-world truth.

The phrase mappings and role vocabulary are small, hand-written English
rules, not a general semantic parser. No WordNet corpus is required.
The same rules apply across topics. English grammar and wording still affect
coverage. Review uncertain claims and test representative examples before
using the score for automated decisions.
