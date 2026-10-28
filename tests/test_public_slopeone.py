import os
import unittest
import pandas as pd
from src.slope_one import SlopeOneRecommender


class TestPublicSlopeOneRecommender(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        cls.train_path = os.path.join(cls.data_dir, 'movie_ratings_train.csv')
        cls.test_path = os.path.join(cls.data_dir, 'movie_ratings_test.csv')

        cls.train_df = pd.read_csv(cls.train_path)
        cls.test_df = pd.read_csv(cls.test_path)

    def test_initialization(self):
        """Verify model parameter assignments."""
        model = SlopeOneRecommender(min_freq=2)
        self.assertEqual(model.min_freq, 2)

    def test_fit_populates_data(self):
        """Verify model builds deviation and frequency maps upon fitting."""
        model = SlopeOneRecommender()
        model.fit(self.train_df)

        self.assertGreater(len(model.user_ratings), 0)
        self.assertGreater(len(model.dev), 0)
        self.assertGreater(len(model.freq), 0)

    def test_prediction_bounds(self):
        """Verify predictions fall within [0.5, 5.0] range."""
        model = SlopeOneRecommender()
        model.fit(self.train_df)

        sample = self.test_df.iloc[0]
        pred = model.predict_rating(sample['userId'], sample['movieId'])

        self.assertIsInstance(pred, float)
        self.assertGreaterEqual(pred, 0.5)
        self.assertLessEqual(pred, 5.0)

    def test_unseen_user_fallback(self):
        """Verify fallback for completely unseen users."""
        model = SlopeOneRecommender()
        model.fit(self.train_df)

        pred = model.predict_rating(target_user=-999, target_movie=1)
        self.assertAlmostEqual(pred, model.global_mean, places=4)


if __name__ == '__main__':
    unittest.main()