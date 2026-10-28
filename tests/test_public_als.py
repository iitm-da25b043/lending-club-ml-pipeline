import os
import unittest
import pandas as pd
from src.als import ALSRecommender


class TestPublicALSRecommender(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        cls.train_path = os.path.join(cls.data_dir, 'movie_ratings_train.csv')
        cls.test_path = os.path.join(cls.data_dir, 'movie_ratings_test.csv')

        cls.train_df = pd.read_csv(cls.train_path)
        cls.test_df = pd.read_csv(cls.test_path)

    def test_initialization(self):
        """Verify model hyperparameter assignments upon creation."""
        model = ALSRecommender(n_factors=6, reg=0.1, n_epochs=3)
        self.assertEqual(model.n_factors, 6)
        self.assertEqual(model.reg, 0.1)
        self.assertEqual(model.n_epochs, 3)

    def test_fit_populates_biases_and_factors(self):
        """Verify that fitting training data populates parameters and mean correctly."""
        model = ALSRecommender(n_factors=3, n_epochs=1)
        model.fit(self.train_df)

        self.assertGreater(model.global_mean, 0.0)
        self.assertGreater(len(model.user_factors), 0)
        self.assertGreater(len(model.item_factors), 0)

    def test_cold_start_fallback(self):
        """Verify fallback prediction bounds for unseen user/item combinations."""
        model = ALSRecommender(n_factors=3, n_epochs=1)
        model.fit(self.train_df)

        # Completely non-existent user and movie IDs
        pred = model.predict_rating(target_user=-999, target_movie=-888)
        self.assertIsInstance(pred, float)
        self.assertGreaterEqual(pred, 0.5)
        self.assertLessEqual(pred, 5.0)

    def test_prediction_output_bounds(self):
        """Verify single prediction on test dataset is within expected rating range."""
        model = ALSRecommender(n_factors=3, n_epochs=1)
        model.fit(self.train_df)

        sample = self.test_df.iloc[0]
        pred = model.predict_rating(sample['userId'], sample['movieId'])
        self.assertGreaterEqual(pred, 0.5)
        self.assertLessEqual(pred, 5.0)


if __name__ == '__main__':
    unittest.main()