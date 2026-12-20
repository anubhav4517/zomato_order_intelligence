"""Item-based collaborative filtering exactly as specified in Part C task 5."""
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("user_id", "restaurant_id", "rating")


class ItemCF:
    """Mean-centred item-item cosine similarity with at most 10 positive neighbours."""

    def __init__(self, n_neighbours=10):
        if int(n_neighbours) < 1:
            raise ValueError("n_neighbours must be at least 1")
        self.k = int(n_neighbours)
        self._fitted = False

    def fit(self, ratings):
        """ratings: DataFrame with user_id, restaurant_id, rating."""
        missing = [c for c in REQUIRED_COLUMNS if c not in ratings.columns]
        if missing:
            raise ValueError(f"ratings is missing columns: {missing}")
        ratings = ratings[list(REQUIRED_COLUMNS)]
        if ratings.empty:
            raise ValueError("ratings is empty")
        if ratings["rating"].isna().any():
            raise ValueError("ratings contains missing rating values")
        if ratings.duplicated(["user_id", "restaurant_id"]).any():
            raise ValueError("ratings contains duplicate user_id/restaurant_id pairs")

        self.global_mean = float(ratings["rating"].mean())
        self.user_mean = ratings.groupby("user_id")["rating"].mean()
        self.items = np.sort(ratings["restaurant_id"].unique())
        self.item_pos = {item: n for n, item in enumerate(self.items)}
        centred = ratings["rating"] - ratings["user_id"].map(self.user_mean)
        # user x item matrix of centred ratings; an unrated entry counts as 0
        self.matrix = (ratings.assign(c=centred).pivot(index="user_id", columns="restaurant_id", values="c")
                       .reindex(columns=self.items).fillna(0.0))
        m = self.matrix.to_numpy()
        norms = np.linalg.norm(m, axis=0)
        norms[norms == 0] = 1.0                        # avoid dividing by zero for an all-zero column
        self.sim = (m.T @ m) / np.outer(norms, norms)  # item-item cosine similarity
        # what each user rated (centred value), kept as a dict for fast look-ups
        self.rated = {u: dict(zip(g["restaurant_id"], g["c"]))
                      for u, g in ratings.assign(c=centred).groupby("user_id")}
        self._fitted = True
        return self

    def predict(self, user, item):
        if not self._fitted:
            raise RuntimeError("call fit() before predict()")
        if user not in self.rated:
            return self.global_mean                    # user with no training rating
        mean = float(self.user_mean[user])
        if item not in self.item_pos:
            return mean
        sims = self.sim[self.item_pos[item]]
        cand = [(sims[self.item_pos[j]], j, c) for j, c in self.rated[user].items()
                if j != item and sims[self.item_pos[j]] > 0]
        if not cand:
            return mean                                # no neighbour with positive similarity
        cand.sort(key=lambda t: (-t[0], t[1]))         # highest similarity, ties -> smaller restaurant_id
        top = cand[: self.k]
        num = sum(s * c for s, _, c in top)
        den = sum(abs(s) for s, _, _ in top)
        return float(mean + num / den)

    def recommend(self, user, all_items, already_rated, n=5):
        """Top-n unrated restaurants, by predicted rating (rounded to 6 dp), ties -> smaller id."""
        if n <= 0:
            return []
        rated_set = set(already_rated)
        preds = [(round(self.predict(user, i), 6), i) for i in all_items if i not in rated_set]
        preds.sort(key=lambda t: (-t[0], t[1]))
        return preds[:n]