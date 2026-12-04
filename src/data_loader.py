"""Dynamic dataset loader and Holdout / Stratified K-Fold partitioner."""

import io
from typing import List, Tuple
import numpy as np
import pandas as pd


class DatasetLoader:
    """Loads tabular datasets and provides Holdout and Stratified K-Fold splitting."""

    ID_LIKE_NAMES = {"#", "id", "tid", "row", "index", "instance", "شماره", "ردیف"}

    @classmethod
    def load_from_csv_string(cls, csv_text: str) -> pd.DataFrame:
        """Parse CSV string into a clean DataFrame."""
        df = pd.read_csv(io.StringIO(csv_text.strip()), dtype=str, keep_default_na=False)
        df.columns = [str(c).strip() for c in df.columns]
        for col in df.columns:
            df[col] = df[col].astype(str).str.strip()
        df = df[df.apply(lambda r: any(val != "" for val in r), axis=1)].reset_index(drop=True)
        return df

    @classmethod
    def detect_features_and_target(
        cls,
        df: pd.DataFrame,
        target_col: str = "",
        drop_id_cols: bool = True,
    ) -> Tuple[List[str], str]:
        """Automatically detect feature columns and target class column."""
        cols = list(df.columns)
        if len(cols) < 2:
            raise ValueError("مجموعه داده باید حداقل دارای ۲ ستون باشد.")

        chosen_target = target_col if (target_col and target_col in cols) else cols[-1]
        feature_cols: List[str] = []

        for c in cols:
            if c == chosen_target:
                continue
            if drop_id_cols and c.lower() in cls.ID_LIKE_NAMES and df[c].nunique() == len(df):
                continue
            feature_cols.append(c)

        if not feature_cols:
            feature_cols = [c for c in cols if c != chosen_target]

        return feature_cols, chosen_target

    @staticmethod
    def stratified_holdout_split(
        df: pd.DataFrame,
        target_col: str,
        test_ratio: float = 0.3,
        random_state: int = 42,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Partition dataset into Stratified Train and Test sets preserving class distribution."""
        rng = np.random.default_rng(random_state)
        train_indices: List[int] = []
        test_indices: List[int] = []

        for _, group in df.groupby(target_col, sort=False):
            idx_arr = group.index.to_numpy().copy()
            rng.shuffle(idx_arr)
            n_test = max(1, int(round(len(idx_arr) * test_ratio))) if len(idx_arr) > 1 else 0
            test_indices.extend(idx_arr[:n_test].tolist())
            train_indices.extend(idx_arr[n_test:].tolist())

        if not train_indices:
            train_indices = test_indices
        return df.loc[train_indices].reset_index(drop=True), df.loc[test_indices].reset_index(drop=True)

    @staticmethod
    def stratified_k_fold_indices(
        df: pd.DataFrame,
        target_col: str,
        k: int = 5,
        random_state: int = 42,
    ) -> List[Tuple[List[int], List[int]]]:
        """Generate k stratified (train_indices, val_indices) folds."""
        k = max(2, min(k, len(df)))
        rng = np.random.default_rng(random_state)
        folds: List[List[int]] = [[] for _ in range(k)]

        for _, group in df.groupby(target_col, sort=False):
            idx_arr = group.index.to_numpy().copy()
            rng.shuffle(idx_arr)
            for i, idx_val in enumerate(idx_arr):
                folds[i % k].append(int(idx_val))

        splits: List[Tuple[List[int], List[int]]] = []
        all_idx = set(range(len(df)))
        for fold_i in range(k):
            val_idx = sorted(folds[fold_i])
            train_idx = sorted(list(all_idx - set(val_idx)))
            if not train_idx:
                train_idx = val_idx
            splits.append((train_idx, val_idx))

        return splits
