import json
import unittest
from pathlib import Path

from checker import check


class CheckerTests(unittest.TestCase):
    def test_examples_and_source_offsets(self):
        examples = Path(__file__).resolve().parents[1] / "examples" / "examples.json"
        for case in json.loads(examples.read_text(encoding="utf-8")):
            reference, answer = case["reference"], case["answer"]
            with self.subTest(answer=answer):
                result = check(reference, answer)
                self.assertEqual(result, check(reference, answer))
                self.assertEqual(result["verified_fraction"], case["fraction"])
                self.assertEqual([c["verdict"] for c in result["claims"]], case["verdicts"])
                for claim in result["claims"]:
                    self.assertEqual(answer[claim["start"]:claim["end"]], claim["text"])
                    for span in claim["evidence"]:
                        self.assertEqual(reference[span["start"]:span["end"]], span["text"])

    def assert_verdict(self, source, answer, expected):
        claims = check(source, answer)["claims"]
        self.assertEqual([item["verdict"] for item in claims], [expected])

    def test_text_only(self):
        cases = [
            ("It isn't open.", "It is open.", "contradicted"),
            ("Cats can swim.", "Cats cannot swim.", "contradicted"),
            ("Birds do not eat seeds.", "Birds eat seeds.", "contradicted"),
            ("Mira doesn't teach art.", "Mira teaches art.", "contradicted"),
            ("Dogs are allowed.", "Dogs are prohibited.", "contradicted"),
            ("Dogs are allowed in parks.", "Dogs are permitted in parks.", "supported"),
            ("Dogs are allowed in parks.", "Dogs are prohibited in shops.", "uncertain"),
            ("Kim and Lee are here.", "Kim and Lee are here.", "supported"),
            ("Visitors must register.", "Visitors are required to register.", "supported"),
            ("Visitors are allowed to register.", "Visitors must register.", "uncertain"),
            ("Visitors are forbidden to enter.", "Visitors are permitted to enter.", "contradicted"),
            ("Admission is free on Sundays.", "Admission is free.", "uncertain"),
            ("If it rains, the gate is closed.", "The gate is closed.", "uncertain"),
            ("The gate is open. The gate is not open.", "The gate is open.", "uncertain"),
            ("Ava helps Noor.", "Noor helps Ava.", "uncertain"),
            ("Tea is hot.", "The moon orbits Earth.", "not_found"),
            ("Is the bridge open?", "The bridge is open.", "not_found"),
        ]
        for source, answer, verdict in cases:
            with self.subTest(source=source):
                self.assert_verdict(source, answer, verdict)

    def test_same_rule_across_names_and_topics(self):
        for actor, action in [("Amina", "publish notes"), ("José", "play chess"),
                              ("Robots", "move cargo")]:
            self.assert_verdict(f"{actor} must {action}.",
                                f"{actor} must not {action}.", "contradicted")

    def test_quantities(self):
        for source, answer, expected in [
            ("at most 20", "at most 25", "supported"),
            ("at most 20", "at most 10", "uncertain"),
            ("at most 10", "at least 11", "contradicted"),
            ("10 kg", "10 lb", "uncertain"),
            ("3.5 kg", "3.50 kg", "supported"),
            ("$15", "$20", "contradicted"),
        ]:
            with self.subTest(source=source, answer=answer):
                self.assert_verdict("The limit is " + source, "The limit is " + answer, expected)
        self.assert_verdict("We reply within 7 days.", "We reply within 3 days.", "uncertain")
        self.assert_verdict("It opens at 10 am.", "It opens at 11 am.", "contradicted")
        self.assert_verdict("It is not within 3 days.", "It is not within 7 days.", "uncertain")

    def test_omissions_are_separate(self):
        fact = "The trail is open."
        missing = "Dogs must stay outside."
        result = check(fact + " " + missing, fact, [fact, missing])
        self.assertTrue(result["fully_verified"])
        self.assertEqual(result["unverified_required_facts"], [missing])

    def test_empty_answer(self):
        result = check("Snow is white.", "")
        self.assertIsNone(result["verified_fraction"])
        self.assertFalse(result["fully_verified"])

    def test_return_policy(self):
        reference = (
            "Customers may return items within 30 days of delivery for a full refund. "
            "Items must be unused and in original packaging. "
            "Refunds are issued to the original payment method within 5-7 business days."
        )
        answer = (
            "You can return unused items within 30 days of delivery. "
            "They must be in the original packaging. "
            "The refund goes back to your original payment method."
        )
        for text in (reference, reference.replace("issued to", "issuedto")):
            result = check(text, answer)
            self.assertEqual(result["counts"]["supported"], 3)
            self.assertEqual(len(result["claims"][0]["evidence"]), 2)
            for claim in result["claims"]:
                for span in claim["evidence"]:
                    self.assertEqual(span["text"], text[span["start"]:span["end"]])

        for old, new in [("unused", "damaged"), ("30", "60"), ("delivery", "purchase"),
                         ("original packaging", "any packaging"), ("payment method", "account")]:
            with self.subTest(change=new):
                self.assertFalse(check(reference, answer.replace(old, new))["fully_verified"])

    def test_other_domains_and_false_joins(self):
        source = ("Users may upload files. Files must be encrypted and in ZIP format. "
                  "Notifications are sent to the registered address within 2 hours.")
        answer = ("You can upload encrypted files. They must be in the ZIP format. "
                  "The notification goes to your registered address.")
        self.assertEqual(check(source, answer)["counts"]["supported"], 3)
        for change in [
            source.replace("Files must", "Backups must"),
            source.replace("Users", "Admins"),
            source.replace("upload files", "upload files for a fee"),
            source.replace("may upload", "may not upload"),
            source.replace("are sent", "are never sent"),
        ]:
            with self.subTest(change=change):
                self.assertFalse(check(change, answer)["fully_verified"])
        self.assert_verdict("Badges must be visible and clean.", "Badges must be clean.", "supported")
        self.assert_verdict("Badges must be visible and clean.", "They must be clean.", "uncertain")

    def test_signals(self):
        source = "Mira approved the grant in Paris on June 4, 2025 for $100."
        answer = "Mira approved the grant in Rome on June 5, 2025 for $500."
        claim = check(source, answer)["claims"][0]
        self.assertEqual(claim["verdict"], "uncertain")
        signals = claim["signals"]
        self.assertIn("Rome", signals["missing_entities"])
        self.assertEqual(signals["missing_values"], ["$500", "june 5, 2025"])
        for key in ("word_recall", "lemma_recall", "entity_precision", "2gram_recall", "3gram_recall"):
            self.assertGreater(signals[key], 0)
            self.assertLess(signals[key], 1)
        self.assert_verdict("Mira approved it.", "Mira did not approve it.", "contradicted")
        self.assert_verdict("The gate is open.", "The gate is closed.", "contradicted")
        result = check("Some prices may increase.", "All prices decrease.")
        self.assertEqual(result["claims"][0]["signals"]["changes"], ["hedge", "quantifier", "antonym"])
        self.assertFalse(result["fully_verified"])

    def test_stemming_improves_retrieval_without_proving_support(self):
        for source, answer in [("Companies are hiring.", "A company hires."),
                               ("Boxes arrive.", "Box arrived."),
                               ("Libraries close.", "Library closes.")]:
            with self.subTest(answer=answer):
                claim = check(source, answer)["claims"][0]
                self.assertEqual(claim["signals"]["stem_recall"], 1)
                self.assertEqual(claim["signals"]["missing_entities"], [])
                self.assertEqual(claim["verdict"], "uncertain")

    def test_bm25_rare_term_and_word_order(self):
        result = check("Books sell. Books arrive. Maps ship.", "Books include maps.")
        self.assertEqual(result["claims"][0]["evidence"][0]["text"], "Maps ship.")
        claim = check("Ava helps Noor.", "Noor helps Ava.")["claims"][0]
        self.assertEqual(claim["signals"]["word_recall"], 1)
        self.assertEqual(claim["signals"]["2gram_recall"], 0)
        self.assertEqual(claim["verdict"], "uncertain")


if __name__ == "__main__":
    unittest.main()
