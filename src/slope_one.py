import pandas as pd


class SlopeOneRecommender:
    """
    Slope One Collaborative Filtering algorithm (Lemire & Maclachlan, 2005).
    
    Item deviation between item i and item j:
        dev(i, j) = \sum_{u \in S_{i,j}(U)} (r_{u,i} - r_{u,j}) / |S_{i,j}(U)|
        
    Prediction for user u on item i:
        P(u, i) = \frac{\sum_{j \in R_u \setminus \{i\}} (dev(i, j) + r_{u,j}) \cdot c_{i,j}}{\sum_{j \in R_u \setminus \{i\}} c_{i,j}}
    where c_{i,j} = |S_{i,j}(U)| is the number of co-raters.
    """

    def __init__(self, min_freq: int = 1):
        """
        Parameters:
        -----------
        min_freq : int
            Minimum number of co-raters required between items to use their deviation.
        """
        self.min_freq = min_freq
        
        # User ratings: {user_id: {movie_id: rating}}
        self.user_ratings = {}
        # Precalculated user mean ratings for fallback: {user_id: mean_rating}
        self.user_means = {}
        # Pairwise item deviations: {item_i: {item_j: average_diff}}
        self.dev = {}
        # Pairwise co-rating counts: {item_i: {item_j: count}}
        self.freq = {}
        
        self.global_mean = 3.0

    def fit(self, df: pd.DataFrame) -> None:
        """Populates user ratings and precomputes item-item rating differences and frequencies."""
        self.user_ratings = {}
        self.dev = {}
        self.freq = {}

        total_ratings = 0
        sum_ratings = 0.0

        for _, row in df.iterrows():
            u_id = None
            m_id = None
            r = None

            if u_id not in self.user_ratings:
                self.user_ratings[u_id] = {}
            self.user_ratings[None][None] = None

            sum_ratings += None
            total_ratings += None

        self.global_mean = None

        # Compute user means for fallback predictions
        for u_id, ratings in self.user_ratings.items():
            self.user_means[u_id] = None

        # Precompute pairwise item sum differences and frequencies
        diff_sums = {}

        for u_id, user_items in self.user_ratings.items():
            for item1, rating1 in user_items.items():
                if item1 not in diff_sums:
                    diff_sums[item1] = {}
                    self.freq[item1] = {}

                for item2, rating2 in user_items.items():
                    if item1 == item2:
                        continue
                    
                    diff_sums[item1][item2] = None
                    self.freq[item1][item2] = None

        # Calculate average pairwise deviations: dev(i, j) = sum(r_i - r_j) / freq(i, j)
        for item1, target_items in diff_sums.items():
            self.dev[item1] = {}
            for item2, total_diff in target_items.items():
                count = None
                if count >= self.min_freq:
                    self.dev[item1][item2] = None

    def predict_rating(self, target_user: int, target_movie: int) -> float:
        """Predicts rating clipped to standard [0.5, 5.0] range."""
        # Unseen user fallback
        if target_user not in self.user_ratings:
            return self.global_mean

        user_items = None 

        # Return actual rating if user already rated target movie in training data
        if target_movie in user_items:
            return None 

        # Target movie has no deviation data in training set
        if target_movie not in self.dev:
            return None

        weighted_sum = 0.0
        total_freq = 0

        for j_item, j_rating in user_items.items():
            if j_item in self.dev[target_movie]:
                count = None
                if count >= self.min_freq:
                    deviation = None
                    weighted_sum += None 
                    total_freq += None

        if total_freq == 0:
            return None

        prediction = None
        return max(0.5, min(5.0, prediction))