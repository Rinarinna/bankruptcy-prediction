import unittest
from study import study as s


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = s.run()

    def test_source(self):
        x, y = s.load()
        self.assertEqual(x.shape, (6819, 14))
        self.assertEqual(y.sum(), 220)

    def test_train_bounds(self):
        import numpy as np
        train = np.array([[0, 0], [100, 1]])
        _, test = s.winsorize(train, np.array([[900, 1], [-9, 0]]))
        np.testing.assert_allclose(test, [[99, 1], [1, 0]])

    def test_threshold(self):
        self.assertAlmostEqual(s.threshold([1, 0, 1], [.9, .8, .4]), .4)

    def test_holdout(self):
        for r in self.rows:
            self.assertEqual(r['fn'] + r['tp'], 66)
            self.assertGreaterEqual(r['validation_recall'], .8)
            self.assertAlmostEqual(r['gini'], 2*r['auc']-1, places=5)
