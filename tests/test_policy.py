"""Policy comparisons must bind amounts to the right service and scope."""

import unittest

from checker import check, report


class PolicyTests(unittest.TestCase):
    def test_combined_policy(self):
        reference = (
            "Orders above ₹999 qualify for free delivery. "
            "Cash on delivery is available for orders up to ₹5,000. "
            "COD orders carry a handling fee of ₹40."
        )
        answer = (
            "Delivery is free above ₹999. "
            "Cash on delivery is available up to ₹5,000 with a ₹40 fee. "
            "UPI payments get 5% cashback."
        )
        result = check(reference, answer)
        claims = report(result, brief=True)["claims"]
        self.assertEqual([c["label"] for c in claims], ["supported", "supported", "not_found"])
        self.assertEqual(len(claims[1]["evidence"]), 2)
        self.assertEqual(result["verified_fraction"], 2 / 3)
        self.assertEqual(result["faithfulness"], 3 / 4)
        for claim in result["claims"]:
            for span in claim["evidence"]:
                self.assertEqual(reference[span["start"]:span["end"]], span["text"])

    def test_reordered_benefits(self):
        for subject, amount, benefit in [
            ("Scores", "80%", "tutoring"), ("Transfers", "$100", "processing"),
            ("Bookings", "€300", "breakfast"),
        ]:
            source = f"{subject} above {amount} qualify for free {benefit}."
            answer = f"{benefit} is free over {amount}."
            with self.subTest(subject=subject):
                self.assertTrue(check(source, answer)["fully_verified"])
                for changed in ["at least", "below", "up to"]:
                    self.assertFalse(check(source, answer.replace("over", changed))["fully_verified"])
                self.assertFalse(check("Premium " + source, answer)["fully_verified"])
                self.assertFalse(check(source + " Members above $5 get free " + benefit + ".",
                                       answer)["fully_verified"])

    def test_nonadjacent_evidence_and_abbreviations(self):
        fee = "IBT transfers carry a processing fee of $3."
        service = "Instant bank transfer is available for transfers not exceeding $200."
        answer = "Instant bank transfer is available up to $200 with a $3 fee."
        for source in (fee + " The office is closed. " + service, service + " " + fee):
            result = check(source, answer)
            self.assertTrue(result["fully_verified"])
            self.assertEqual([p["text"] for p in result["claims"][0]["evidence"]], [service, fee])
        ambiguous = service + " International bank transfer is available up to $300. " + fee
        self.assertFalse(check(ambiguous, answer)["fully_verified"])

    def test_no_fee_borrowing(self):
        source = "Express pickup is available for bookings up to £100. "
        answer = "Express pickup is available up to £100 with a £7 fee."
        for extra, expected in [
            ("", "uncertain"),
            ("EP bookings carry a fee of £9.", "contradicted"),
            ("EP bookings carry a fee of $7.", "uncertain"),
            ("EP orders carry a fee of £7.", "uncertain"),
            ("Other bookings carry a fee of £7.", "uncertain"),
            ("EP bookings carry a fee of £7. EP bookings carry a fee of £8.", "uncertain"),
        ]:
            with self.subTest(extra=extra):
                claim = check(source + extra, answer)["claims"][0]
                self.assertEqual(claim["verdict"], "partially_supported")
                self.assertEqual(claim["facts"][1]["verdict"], expected)
