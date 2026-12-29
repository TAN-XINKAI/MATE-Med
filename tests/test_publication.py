"""Regression checks for documentation and matrix orientation."""
import unittest

from scripts.check_docs import expressions
from scripts.transitions import Transitions


class Publication(unittest.TestCase):
    def test_math_guard(self):
        for bad in (r"\operatorname{median}", "a_{<t}", r"\frac{a}{b", "}{", r"\left(x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                expressions("```math\n" + bad + "\n```", "mock.md")
        for bad in ("$x", "$$ \nx", "```math\nx"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                expressions(bad, "mock.md")
        ok = expressions("```math\na_{\\lt t}\n```\n$y$ and `$ignored`", "mock.md")
        self.assertEqual([f[2] for f in ok], [True, False])

    def test_synthetic_transition_order(self):
        rows = [dict(before=i, **{f"after{j}": 0 for j in range(5)}) for i in range(5)]
        rows[3]["after4"], rows[4]["after2"], rows[0]["after4"] = 6, 2, 4
        t = Transitions.parse(reversed(rows))
        self.assertEqual((t.gained, t.lost, t.net, t.near_share), (10, 2, 8, 60))
        with self.assertRaises(ValueError):
            Transitions.parse(rows + [rows[0]])
        rows[3]["after4"] = -1
        with self.assertRaises(ValueError):
            Transitions.parse(rows)
