import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any


class CreditPipeline:
    """
    Four-stage ML Pipeline

    Stages:
      1. Anomaly Detection
      2. Preprocessing
      3. Clustering
      4. Classification
      5. Regression
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

        # Schema definition
        self.num_features = [
            "loan_amnt",
            "annual_inc",
            "dti",
            "revol_util",
            "fico_range_high",
            "open_acc",
            "total_acc",
            "id",
        ]
        self.cat_features = [
            "term",
            "grade",
        ]
        # numerics that keep full weight in the distance space; the rest
        # (loan size, utilisation, id) only feed the trees
        self.dist_features = [
            "annual_inc",
            "dti",
            "fico_range_high",
            "open_acc",
            "total_acc",
        ]
        # purposes that refinance existing debt (~78% of loans)
        self.refi_purposes = ["debt_consolidation", "credit_card"]
        # only for the trees, added as tiny-scale code columns
        self.extra_features = [
            "home_ownership",
            "verification_status",
            "purpose",
            "addr_state",
        ]

        # Preprocessing parameters
        self.mean_ = None
        self.std_ = None
        self.cat_categories_ = {}

        # Model weights
        self.centroids_ = None
        self.class_trees = None
        self.class_start = None
        self.threshold = 0.5
        self.reg_trees = None
        self.reg_start = None

    # -------------------------------------------------------------------------
    # STAGE 1: Anomaly Detection (Any suitable approach)
    # -------------------------------------------------------------------------
    def stage1_detect_anomalies(
        self, df: pd.DataFrame, contamination: float = 0.05
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Detects extreme numerical outliers
        Returns cleaned DataFrame and binary mask (1 = clean, 0 = anomaly).
        """
        bad = np.zeros(len(df), dtype=bool)
        bad = bad | (df["grade"] == "Z9").values
        bad = bad | (df["home_ownership"] == "UNKNOWN_CORRUPTED").values
        bad = bad | (df["annual_inc"] <= 0).values
        bad = bad | (df["dti"] > 1000).values

        is_clean_mask = (~bad).astype(int)
        df_clean = df[is_clean_mask == 1].reset_index(drop=True)
        return df_clean, is_clean_mask

    # -------------------------------------------------------------------------
    # Custom Feature Preprocessing (Any suitable approach)
    # -------------------------------------------------------------------------
    def fit_transform_preprocessing(self, df: pd.DataFrame) -> np.ndarray:
        """Learns min-max ranges and category lists, returns the matrix."""
        X_num = df[self.num_features].values.astype(float)
        col = self.num_features.index("annual_inc")
        X_num[:, col] = np.log1p(X_num[:, col])
        # min-max scaling to 0..1: mean_ keeps the min, std_ the range
        self.mean_ = X_num.min(axis=0)
        self.std_ = X_num.max(axis=0) - self.mean_
        self.std_[self.std_ == 0] = 1.0
        for c in self.cat_features + self.extra_features:
            self.cat_categories_[c] = sorted(df[c].unique())
        self.centroids_ = None  # new fit, so clusters must be found again
        return self.transform_preprocessing(df)

    def transform_preprocessing(self, df: pd.DataFrame) -> np.ndarray:
        """Transforms data using previously fitted parameters.

        Columns: [segment part | tree-only part x 0.001]
        Segment part = min-max numerics of self.dist_features plus one-hot
        of term (36 / 60) and purpose group (refinancing / new spending).
        These define 4 customer segments, and the clustering sees them.
        Tree-only part = loan size, utilisation, id, grade one-hot,
        grade x time and category codes. Trees split on quantiles, so the
        0.001 scale does not change them, but it keeps these columns out
        of the distances.
        """
        X_num = df[self.num_features].values.astype(float)
        col = self.num_features.index("annual_inc")
        X_num[:, col] = np.log1p(X_num[:, col])
        X_num = (X_num - self.mean_) / self.std_
        dist = [c in self.dist_features for c in self.num_features]
        dist = np.array(dist)

        term60 = (df["term"].values == 60).astype(float)
        refi = df["purpose"].isin(self.refi_purposes).values.astype(float)
        seg = np.column_stack([term60, 1 - term60, refi, 1 - refi])

        tree = [X_num[:, ~dist]]
        # grade x time: id grows with issue date and the rate for
        # each grade changed during the year
        t = X_num[:, self.num_features.index("id")]
        for v in self.cat_categories_["grade"]:
            g = (df["grade"].values == v).astype(float)
            tree += [g[:, None], (g * t)[:, None]]
        for c in self.extra_features:
            code = np.full(len(df), -1.0)
            for i, v in enumerate(self.cat_categories_[c]):
                code[df[c].values == v] = i
            n_cat = max(len(self.cat_categories_[c]), 1)
            tree.append((code / n_cat)[:, None])
        X_tree = 0.001 * np.hstack(tree)

        return np.hstack([X_num[:, dist], seg, X_tree])

    # -------------------------------------------------------------------------
    # STAGE 2: Clustering
    # -------------------------------------------------------------------------
    def stage2_cluster_users(
        self, X: np.ndarray, n_clusters: int = 4, max_iter: int = 100
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Clustering algorithm to partition instances into k clusters."""
        labels, self.centroids_ = None, self.centroids_

        if self.centroids_ is None:
            # dbscan on a random sample (full data is too big for n^2)
            eps = 0.5
            min_samples = 10
            np.random.seed(self.random_state)
            n = X.shape[0]
            idx = np.random.choice(n, size=min(3000, n), replace=False)
            S = X[idx]
            m = S.shape[0]

            sq = np.sum(S**2, axis=1)
            dist = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * S @ S.T, 0))
            neigh = [np.where(dist[i] <= eps)[0] for i in range(m)]

            # -2 = unvisited, -1 = noise
            lab = np.full(m, -2)
            cid = 0
            for i in range(m):
                if lab[i] != -2:
                    continue
                if len(neigh[i]) < min_samples:
                    lab[i] = -1
                    continue
                lab[i] = cid
                seeds = list(neigh[i])
                seen = set(seeds)
                k = 0
                while k < len(seeds):
                    p = seeds[k]
                    k += 1
                    if lab[p] == -1:
                        lab[p] = cid
                    if lab[p] != -2:
                        continue
                    lab[p] = cid
                    if len(neigh[p]) >= min_samples:
                        for q in neigh[p]:
                            if q not in seen:
                                seeds.append(q)
                                seen.add(q)
                cid += 1

            # keep the biggest n_clusters clusters, use their means as centers
            ids, counts = np.unique(lab[lab >= 0], return_counts=True)
            top = ids[np.argsort(counts)[::-1][:n_clusters]]
            self.centroids_ = np.array([S[lab == c].mean(axis=0) for c in top])
            if len(top) == 0:
                # no cluster found, put everyone in one group
                self.centroids_ = S.mean(axis=0, keepdims=True)

        # every point goes to the closest cluster center
        d = np.zeros((X.shape[0], len(self.centroids_)))
        for j in range(len(self.centroids_)):
            d[:, j] = np.sum((X - self.centroids_[j]) ** 2, axis=1)
        labels = np.argmin(d, axis=1)

        return labels, self.centroids_

    # -------------------------------------------------------------------------
    # STAGE 3: Classification
    # -------------------------------------------------------------------------
    def stage3_train_classifier(
        self, X: np.ndarray, y: np.ndarray, lr: float = 0.1, epochs: int = 1000
    ):
        """Trains Regression Model."""
        # gradient boosting with small regression trees on the 0/1 label
        # (squared loss), so the score works like a default probability
        n_trees = 100
        depth = 4
        min_leaf = 200
        n_bins = 64
        y = y.astype(float)
        n, f = X.shape

        # split candidates: put every column into at most n_bins bins
        edges = []
        B = np.zeros((n, f), dtype=np.int64)
        for j in range(f):
            e = np.unique(np.quantile(X[:, j], np.linspace(0, 1, n_bins)[1:]))
            edges.append(e)
            B[:, j] = np.searchsorted(e, X[:, j], side="right")

        self.class_start = y.mean()
        self.class_trees = []
        p = np.full(n, self.class_start)
        for _ in range(n_trees):
            g = y - p  # what is still left to explain
            node = np.zeros(n, dtype=np.int64)
            feats = []
            thrs = []
            for d in range(depth):
                nn = 2**d
                best_gain = np.zeros(nn)
                best_f = np.full(nn, -1)
                best_b = np.zeros(nn, dtype=np.int64)
                tot_g = np.bincount(node, g, nn)
                tot_c = np.bincount(node, minlength=nn)
                for j in range(f):
                    # sums of g and counts per (node, bin), then cumulative
                    # sums give the left side of every possible split
                    idx = node * (n_bins + 1) + B[:, j]
                    size = nn * (n_bins + 1)
                    sg = np.bincount(idx, g, size).reshape(nn, -1).cumsum(1)
                    sc = np.bincount(idx, minlength=size)
                    sc = sc.reshape(nn, -1).cumsum(1)
                    rg = tot_g[:, None] - sg
                    rc = tot_c[:, None] - sc
                    gain = sg**2 / (sc + 1) + rg**2 / (rc + 1)
                    gain = gain - (tot_g**2 / (tot_c + 1))[:, None]
                    gain[(sc < min_leaf) | (rc < min_leaf)] = -1
                    b = gain.argmax(axis=1)
                    bg = gain[np.arange(nn), b]
                    better = bg > best_gain
                    best_gain[better] = bg[better]
                    best_f[better] = j
                    best_b[better] = b[better]
                thr = np.zeros(nn)
                for k in range(nn):
                    if best_f[k] >= 0:
                        thr[k] = edges[best_f[k]][best_b[k]]
                fn = best_f[node]
                go = (fn >= 0) & (X[np.arange(n), np.maximum(fn, 0)] >= thr[node])
                node = node * 2 + go
                feats.append(best_f)
                thrs.append(thr)
            n_leaf = 2**depth
            leaf = np.bincount(node, g, n_leaf)
            leaf = lr * leaf / (np.bincount(node, minlength=n_leaf) + 1)
            p = p + leaf[node]
            self.class_trees.append((feats, thrs, leaf))

        # pick the threshold with the best macro F1 on the train data
        best_t = 0.5
        best_f1 = -1.0
        for t in np.arange(0.05, 0.96, 0.01):
            pred = (p >= t).astype(int)
            f1_sum = 0.0
            for c in [0, 1]:
                tp = np.sum((pred == c) & (y == c))
                fp = np.sum((pred == c) & (y != c))
                fn = np.sum((pred != c) & (y == c))
                if tp > 0:
                    f1_sum += 2 * tp / (2 * tp + fp + fn)
            if f1_sum / 2 > best_f1:
                best_f1 = f1_sum / 2
                best_t = t
        self.threshold = best_t

    def stage3_predict_default(self, X: np.ndarray) -> np.ndarray:
        """Predicts binary classification output (0 = Paid, 1 = Default)."""
        n = X.shape[0]
        p = np.full(n, self.class_start)
        for feats, thrs, leaf in self.class_trees:
            node = np.zeros(n, dtype=np.int64)
            for d in range(len(feats)):
                fn = feats[d][node]
                x = X[np.arange(n), np.maximum(fn, 0)]
                node = node * 2 + ((fn >= 0) & (x >= thrs[d][node]))
            p = p + leaf[node]

        return (p >= self.threshold).astype(int)

    # -------------------------------------------------------------------------
    # STAGE 4: Regression
    # -------------------------------------------------------------------------
    def stage4_train_regressor(self, X: np.ndarray, y: np.ndarray, alpha: float = 1.0):
        """
        Regression model for data
        """
        # gradient boosting with regression trees (squared loss),
        # alpha = L2 penalty on the leaf values, same tree code as stage 3
        n_trees = 100
        depth = 6
        min_leaf = 50
        lr = 0.1
        n_bins = 64
        y = y.astype(float)
        n, f = X.shape

        edges = []
        B = np.zeros((n, f), dtype=np.int64)
        for j in range(f):
            e = np.unique(np.quantile(X[:, j], np.linspace(0, 1, n_bins)[1:]))
            edges.append(e)
            B[:, j] = np.searchsorted(e, X[:, j], side="right")

        self.reg_start = y.mean()
        self.reg_trees = []
        p = np.full(n, self.reg_start)
        for _ in range(n_trees):
            g = y - p
            node = np.zeros(n, dtype=np.int64)
            feats = []
            thrs = []
            for d in range(depth):
                nn = 2**d
                best_gain = np.zeros(nn)
                best_f = np.full(nn, -1)
                best_b = np.zeros(nn, dtype=np.int64)
                tot_g = np.bincount(node, g, nn)
                tot_c = np.bincount(node, minlength=nn)
                for j in range(f):
                    idx = node * (n_bins + 1) + B[:, j]
                    size = nn * (n_bins + 1)
                    sg = np.bincount(idx, g, size).reshape(nn, -1).cumsum(1)
                    sc = np.bincount(idx, minlength=size)
                    sc = sc.reshape(nn, -1).cumsum(1)
                    rg = tot_g[:, None] - sg
                    rc = tot_c[:, None] - sc
                    gain = sg**2 / (sc + alpha) + rg**2 / (rc + alpha)
                    gain = gain - (tot_g**2 / (tot_c + alpha))[:, None]
                    gain[(sc < min_leaf) | (rc < min_leaf)] = -1
                    b = gain.argmax(axis=1)
                    bg = gain[np.arange(nn), b]
                    better = bg > best_gain
                    best_gain[better] = bg[better]
                    best_f[better] = j
                    best_b[better] = b[better]
                thr = np.zeros(nn)
                for k in range(nn):
                    if best_f[k] >= 0:
                        thr[k] = edges[best_f[k]][best_b[k]]
                fn = best_f[node]
                go = (fn >= 0) & (X[np.arange(n), np.maximum(fn, 0)] >= thr[node])
                node = node * 2 + go
                feats.append(best_f)
                thrs.append(thr)
            n_leaf = 2**depth
            leaf = np.bincount(node, g, n_leaf)
            leaf = lr * leaf / (np.bincount(node, minlength=n_leaf) + alpha)
            p = p + leaf[node]
            self.reg_trees.append((feats, thrs, leaf))

    def stage4_predict_interest_rate(self, X: np.ndarray) -> np.ndarray:
        """Predicts continuous interest rates."""
        n = X.shape[0]
        p = np.full(n, self.reg_start)
        for feats, thrs, leaf in self.reg_trees:
            node = np.zeros(n, dtype=np.int64)
            for d in range(len(feats)):
                fn = feats[d][node]
                x = X[np.arange(n), np.maximum(fn, 0)]
                node = node * 2 + ((fn >= 0) & (x >= thrs[d][node]))
            p = p + leaf[node]
        return p

    # -------------------------------------------------------------------------
    # Full Pipeline Execution Method
    # -------------------------------------------------------------------------
    def run_full_pipeline(
        self,
        df_raw: pd.DataFrame,
        contamination: float = 0.05,
        n_clusters: int = 4,
    ) -> Dict[str, Any]:
        """Runs stages 1 through 4 sequentially on raw input data."""
        # Stage 1: Anomaly Detection
        df_clean, clean_mask = self.stage1_detect_anomalies(
            df_raw, contamination=contamination
        )

        # Preprocessing Matrix Construction
        X_transformed = self.fit_transform_preprocessing(df_clean)

        # Stage 2: Clustering
        cluster_labels, centroids = self.stage2_cluster_users(
            X_transformed, n_clusters=n_clusters
        )

        # Stage 3: Classification
        y_class = df_clean["is_default"].values
        self.stage3_train_classifier(X_transformed, y_class)
        pred_defaults = self.stage3_predict_default(X_transformed)

        # Stage 4: Regression (Trained on Non-Default Loans)
        non_default_mask = df_clean["is_default"] == 0
        X_reg = X_transformed[non_default_mask]
        y_reg = df_clean.loc[non_default_mask, "int_rate"].values

        self.stage4_train_regressor(X_reg, y_reg)
        pred_int_rates = self.stage4_predict_interest_rate(X_transformed)

        return {
            "df_clean": df_clean,
            "clean_mask": clean_mask,
            "X_transformed": X_transformed,
            "cluster_labels": cluster_labels,
            "centroids": centroids,
            "pred_defaults": pred_defaults,
            "pred_int_rates": pred_int_rates,
        }
