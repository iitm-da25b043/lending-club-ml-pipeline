import json
import math
import os
import unittest
import pandas as pd

from src.collaborative_filtering import UserBasedCF
from src.als import ALSRecommender
from src.slope_one import SlopeOneRecommender


class TestRecommenderBenchmarkPublic(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Load datasets once, set up output paths, and fit all models."""
        cls.repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        cls.data_dir = os.path.join(cls.repo_root, 'data')
        cls.results_dir = os.path.join(cls.repo_root, 'results')

        # Ensure results directory exists
        os.makedirs(cls.results_dir, exist_ok=True)

        cls.train_path = os.path.join(cls.data_dir, 'movie_ratings_train.csv')
        cls.test_path = os.path.join(cls.data_dir, 'movie_ratings_test.csv')

        cls.train_df = pd.read_csv(cls.train_path)
        cls.test_df = pd.read_csv(cls.test_path)

        # Deterministic sample (N=150) for fast execution across student submissions
        sample_size = min(150, len(cls.test_df))
        cls.sampled_test = cls.test_df.sample(n=sample_size, random_state=42)

        # Initialize lightweight configurations for fast benchmark execution
        cls.models = {
            "User-Based CF": UserBasedCF(k_neighbors=5, min_common_items=2),
            "ALS Matrix Factorization": ALSRecommender(n_factors=4, reg=0.05, n_epochs=3, seed=42),
            "Slope One": SlopeOneRecommender(min_freq=1)
        }

        # Fit models on training data
        for name, model in cls.models.items():
            model.fit(cls.train_df)

    def test_compare_all_recommenders_and_save_json(self):
        """Calculates benchmark metrics, prints execution table, and writes to results/benchmarks.json."""
        metrics = {
            name: {"abs_err": [], "sq_err": [], "covered": 0}
            for name in self.models
        }

        # Single pass over sampled test dataset
        for _, row in self.sampled_test.iterrows():
            u_id = int(row['userId'])
            m_id = int(row['movieId'])
            actual = float(row['rating'])

            for name, model in self.models.items():
                pred = model.predict_rating(u_id, m_id)
                err = pred - actual
                global_mean = getattr(model, 'global_mean', 3.0)

                metrics[name]["abs_err"].append(abs(err))
                metrics[name]["sq_err"].append(err ** 2)

                # Count non-default fallback predictions as covered
                if abs(pred - global_mean) > 1e-4:
                    metrics[name]["covered"] += 1

        total_samples = len(self.sampled_test)
        json_output = {}

        # print("\n" + "=" * 65)
        # print(f"{'FAST RECOMMENDER BENCHMARK (N=150 Sampled)':^65}")
        # print("=" * 65)
        # print(f"{'Algorithm':<28} | {'MAE':<8} | {'RMSE':<8} | {'Coverage':<8}")
        # print("-" * 65)

        for name in self.models:
            mae = float(sum(metrics[name]["abs_err"]) / total_samples)
            rmse = float(math.sqrt(sum(metrics[name]["sq_err"]) / total_samples))
            coverage = float(metrics[name]["covered"] / total_samples)

            # Format data for JSON export
            json_output[name] = {
                "MAE": round(mae, 4),
                "RMSE": round(rmse, 4),
                "Coverage": round(coverage, 4)
            }

            #print(f"{name:<28} | {mae:.4f}   | {rmse:.4f}   | {coverage * 100:.1f}%")

            # Validate metric bounds
            self.assertIsInstance(mae, float)
            self.assertLess(mae, 1.25, f"{name} MAE exceeds public threshold.")
            self.assertLess(rmse, 1.50, f"{name} RMSE exceeds public threshold.")

        #print("=" * 65 + "\n")

        # Save metrics to results/benchmarks.json
        json_path = os.path.join(self.results_dir, 'benchmarks.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_output, f, indent=4)

        # Confirm JSON output file was successfully written
        self.assertTrue(os.path.exists(json_path))


if __name__ == '__main__':
    unittest.main()