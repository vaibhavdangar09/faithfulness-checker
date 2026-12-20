"""Regression cases for the claim, fact and omission scores."""

import unittest

from checker import check, report


POLICY = (
    "Customers may return items within 30 days of delivery for a full refund. "
    "Items must be unused and in original packaging. "
    "Refunds are issued to the original payment method within 5-7 business days."
)


class PipelineTests(unittest.TestCase):
    def test_report_and_return_window(self):
        result = check(POLICY, "Items can be returned within 30 days of delivery. "
                       "Your refund will arrive in 2 business days.")
        output = report(result)
        self.assertEqual(list(output), ["claims", "debug"])
        self.assertEqual(report(result, brief=True), {"claims": output["claims"]})
        for claim in output["claims"]:
            self.assertEqual(list(claim), ["text", "label", "evidence"])
            self.assertTrue(all(text in POLICY for text in claim["evidence"]))
        self.assertEqual([c["label"] for c in output["claims"]], ["supported", "uncertain"])
        self.assertEqual(output["debug"]["claims"][1]["rule"], "different_timing_events")
        self.assertEqual(result["required_fact_count"], 2)

    def test_passive_permissions_preserve_scope(self):
        for verb, participle in [("submit", "submitted"), ("upload", "uploaded"),
                                 ("save", "saved"), ("send", "sent")]:
            source = f"Users may {verb} documents within 4 hours."
            claim = f"Documents can be {participle} within 4 hours."
            with self.subTest(verb=verb):
                self.assertTrue(check(source, claim)["fully_verified"])
                self.assertFalse(check(source, claim.replace("4", "8"))["fully_verified"])
                self.assertFalse(check(source.replace("Users", "Managers"), claim)["fully_verified"])
                self.assertFalse(check(source.replace("may", "may not"), claim)["fully_verified"])

    def test_benefits_keep_threshold_currency_and_conditions(self):
        source = "We do not ship to PO boxes. Orders over ₹999 qualify for free standard shipping."
        answer = "We ship to PO boxes. Orders over ₹999 get free standard shipping."
        labels = [c["label"] for c in report(check(source, answer))["claims"]]
        self.assertEqual(labels, ["contradicted", "supported"])
        source = "Scores above 80% qualify for free tutoring."
        claim = "Scores above 80% receive free tutoring."
        self.assertTrue(check(source, claim)["fully_verified"])
        for change in ["below 80%", "above 70%", "above ₹80", "at least 80%"]:
            self.assertFalse(check(source, claim.replace("above 80%", change))["fully_verified"])
        self.assertFalse(check(source, claim.replace("tutoring", "books"))["fully_verified"])
        self.assertFalse(check(source.replace(".", " if approved."), claim)["fully_verified"])

    def test_same_event_time_ranges(self):
        source = "Packages are shipped in 5–7 business days."
        for phrase, expected in [
            ("shipped in 2 business days", "contradicted"),
            ("shipped within 8 business days", "supported"),
            ("shipped in 6 business days", "uncertain"),
            ("shipped in 2 days", "uncertain"),
            ("delivered in 2 business days", "uncertain"),
        ]:
            result = check(source, f"Your package will be {phrase}.")
            self.assertEqual(result["claims"][0]["verdict"], expected)

    def test_invented_perks(self):
        result = check(POLICY, "Returns are accepted within 30 days of delivery. "
                       "Return shipping is free for all orders. "
                       "You will also receive a 10% coupon on your next purchase.")
        self.assertEqual([c["verdict"] for c in result["claims"]],
                         ["supported", "not_found", "not_found"])
        self.assertEqual(result["verified_fraction"], 1 / 3)
        self.assertEqual(result["faithfulness"], 2 / 4)
        self.assertEqual(result["completeness"], 0)

    def test_conditional_is_not_a_guarantee(self):
        answer = ("If you send something back within a month of it arriving, "
                  "you get all your money back, as long as it has not been used.")
        result = check(POLICY, answer)
        claim = result["claims"][0]
        self.assertEqual(claim["verdict"], "partially_supported")
        facts = {f["field"]: f["verdict"] for f in claim["facts"]}
        self.assertEqual(facts["deadline"], "uncertain")
        self.assertEqual(facts["condition"], "supported")
        self.assertEqual(result["completeness"], 0.5)
        self.assertEqual(result["unverified_required_facts"], ["items must be in original packaging."])

    def test_cross_domain_permissions(self):
        for verb, target in [("upload", "files"), ("download", "reports"), ("export", "records")]:
            source = f"Users may {verb} {target} within 2 hours. {target} must be encrypted."
            answer = f"{target[:-1]} {verb}s are permitted within 2 hrs."
            with self.subTest(action=verb):
                result = check(source, answer)
                self.assertTrue(result["fully_verified"])
                self.assertEqual(result["completeness"], 0)
                self.assertFalse(check(source, answer.replace("2", "5"))["fully_verified"])
                self.assertFalse(check(source.replace("Users", "Managers"), answer)["fully_verified"])
                self.assertFalse(check(source.replace("may", "may not"), answer)["fully_verified"])

    def test_condition_binding_and_duplicates(self):
        source = "Users may upload files. Files must be encrypted and in ZIP format."
        answer = "You can upload encrypted files. They must be in the ZIP format."
        result = check(source, answer, ["Files must be encrypted."])
        self.assertEqual(result["required_fact_count"], 2)
        self.assertEqual(result["completeness"], 1)
        self.assertIsNone(check("Birds fly.", "Birds fly.")["completeness"])
        broad = check("Users may upload encrypted files.", "You can upload files.")
        self.assertFalse(broad["fully_verified"])
        self.assertEqual(broad["faithfulness"], 0)

    def test_conditional_outcomes_in_another_domain(self):
        source = "Participants may submit forms for a reward. Forms must be signed."
        answer = "If you submit forms, you receive a reward, provided that they are signed."
        self.assertTrue(check(source, answer)["fully_verified"])
        self.assertFalse(check(source, answer.replace("signed", "unsigned"))["fully_verified"])
        self.assertFalse(check(source, answer.replace("reward", "prize"))["fully_verified"])

    def test_roles_dates_units_and_misleading_overlap(self):
        self.assertTrue(check("Mira approved the request.", "The request was approved by Mira.")["fully_verified"])
        self.assertFalse(check("Mira invited Luis.", "Mira was invited by Luis.")["fully_verified"])
        self.assertTrue(check("Term starts June 4, 2025.", "Term starts 2025-06-04.")["fully_verified"])
        self.assertTrue(check("Cargo weighs 1,200 kilograms.", "Cargo weighs 1200 kg.")["fully_verified"])
        result = check("Travel is permitted.", "Travel insurance is free.")
        self.assertEqual(result["claims"][0]["verdict"], "not_found")
        self.assertIsNone(check("", "")["faithfulness"])
