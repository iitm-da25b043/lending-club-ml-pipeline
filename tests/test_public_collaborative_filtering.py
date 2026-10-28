import os
import unittest
import pandas as pd
from src.collaborative_filtering import UserBasedCF


class TestPublicCollaborativeFiltering(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        cls.train_path = os.path.join(cls.data_dir, 'movie_ratings_train.csv')
        cls.test_path = os.path.join(cls.data_dir, 'movie_ratings_test.csv')
        
        cls.train_df = pd.read_csv(cls.train_path)
        cls.test_df = pd.read_csv(cls.test_path)

    def test_model_initialization(self):
        """Verify model parameters set properly."""
        cf = UserBasedCF(k_neighbors=10, min_common_items=3)
        self.assertEqual(cf.k_neighbors, 10)
        self.assertEqual(cf.min_common_items, 3)

    def test_fit_populates_data(self):
        """Verify model extracts user ratings and user means after fitting."""
        cf = UserBasedCF()
        cf.fit(self.train_df)
        self.assertGreater(len(cf.user_ratings), 0)
        self.assertGreater(len(cf.user_means), 0)

    def test_pearson_bounds(self):
        """Verify Pearson correlation remains bounded between -1.0 and 1.0."""
        cf = UserBasedCF(min_common_items=1)
        cf.fit(self.train_df)
        users = list(cf.user_ratings.keys())
        if len(users) >= 2:
            sim = cf.pearson_correlation(users[0], users[1])
            self.assertGreaterEqual(sim, -1.0)
            self.assertLessEqual(sim, 1.0)

    def test_rating_prediction_bounds(self):
        """Verify predictions are valid numbers within rating bounds [0.5, 5.0]."""
        cf = UserBasedCF()
        cf.fit(self.train_df)
        
        sample_row = self.test_df.iloc[0]
        pred = cf.predict_rating(sample_row['userId'], sample_row['movieId'])
        
        self.assertIsInstance(pred, float)
        self.assertGreaterEqual(pred, 0.5)
        self.assertLessEqual(pred, 5.0)


if __name__ == '__main__':
    unittest.main()