import unittest

from matemed.evaluation import score_group


class Evaluation(unittest.TestCase):
    def test_normalization(self):
        r = score_group("Glioma", ["Glioma.", "meningioma", " GLIOMA ", "glioma!"])
        self.assertEqual(r["both"], 1)
        self.assertEqual(r["individual"], .75)
        self.assertEqual(r["strict"], 0)
        self.assertEqual(r["switch"], 1)

    def test_repeated_errors(self):
        r = score_group("Glioma", ["Meningioma"] * 4)
        self.assertEqual(r["same_wrong"], 1)
        invalid = score_group("Glioma", ["it is glioma"] * 4)
        self.assertEqual(invalid["same_wrong"], 0)
        self.assertEqual(invalid["individual"], 0)
        self.assertEqual(invalid["invalid"], 1)
