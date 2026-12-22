import unittest

from sovbench import prompt, replay, rollout


class HistoryTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(id="0:0", session=0, turn=0, question="What appears?", continued=False,
                 choices=["(A). violin", "(B). drum"], answer="A", turn_type="Real-time"),
            dict(id="0:1", session=0, turn=1, question="What appears?", continued=True,
                 choices=["(A). flute", "(B). piano"], answer="A", turn_type="Proactive"),
        ]

    def test_modes(self):
        def build(mode):
            return prompt(self.rows, ["(B)"], 1, lambda raw: raw[1], mode)
        a, b, c = map(build, ("av-only", "qa-history", "answer-text"))
        self.assertNotIn("Assistant answer", a)
        self.assertIn("(A). violin", b)
        self.assertIn("Assistant answer: (B)", b)
        self.assertNotIn("violin", c)
        self.assertIn("Assistant answer: drum", c)
        self.assertNotIn("(B). drum", c)
        self.assertIn("(B). piano", c)
        self.assertEqual(c.split("Current turn type:")[1], b.split("Current turn type:")[1])

    def test_causal_replay(self):
        calls = []
        def predict(clips, text):
            calls.append((clips, text))
            return "B"
        data = list(rollout(self.rows, ["one", "two"], predict, str.strip, "answer-text"))
        self.assertEqual(calls[0][0], ["one"])
        self.assertNotIn("piano", calls[0][1])
        self.assertEqual(replay(reversed(data), "answer-text", True)["checked_hashes"], 2)
        data[0]["prediction"] = "A"
        with self.assertRaises(ValueError):
            replay(data, "answer-text", True)

    def test_missing_choice(self):
        s = prompt(self.rows, ["E"], 1, str.strip, "answer-text")
        self.assertNotIn("Assistant answer", s)
        self.assertNotIn("violin", s)

    def test_session_boundary(self):
        self.rows[0]["session"] = 1
        with self.assertRaises(ValueError):
            prompt(self.rows, ["A"], 1, str.strip, "answer-text")

    def test_scoring(self):
        data = [dict(r, response="A", prediction="A") for r in self.rows]
        data += [dict(data[1], id="0:2", turn=2, turn_type="Recall", prediction="E"),
                 dict(data[1], id="0:3", turn=3, prediction=""),
                 dict(data[1], id="0:4", turn=4)]
        result = replay(data)
        self.assertEqual(result["overall"], 75)
        self.assertAlmostEqual(result["macro"], 200 / 3)
        self.assertEqual(result["unparsed"], 1)
        self.assertEqual(result["unresolved_choices"], 1)
        with self.assertRaises(ValueError):
            replay(data + data)


if __name__ == "__main__":
    unittest.main()
