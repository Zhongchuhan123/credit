import numpy as np
import pandas as pd


class WOEEncoder:
    def __init__(self, bins=10, eps=1e-6):
        self.bins = bins
        self.eps = eps
        self.woe_maps = {}
        self.bin_edges = {}

    def fit(self, X, y):
        y = pd.Series(y).reset_index(drop=True)
        X = X.reset_index(drop=True)

        if not set(y.unique()).issubset({0, 1}):
            raise ValueError("Target must be binary: 0 (good) or 1 (bad)")

        total_good = y.eq(0).sum()
        total_bad = y.eq(1).sum()

        for col in X.columns:
            x_col = X[col]
            woe_map = {}

            # --- 处理缺失值 ---
            mask_missing = x_col.isna()
            if mask_missing.any():
                missing_good = y[mask_missing].eq(0).sum()
                missing_bad = y[mask_missing].eq(1).sum()
                good_dist = (missing_good + self.eps) / (total_good + 2 * self.eps)
                bad_dist = (missing_bad + self.eps) / (total_bad + 2 * self.eps)
                woe_map['<missing>'] = np.log(good_dist / bad_dist)

            x_clean = x_col[~mask_missing]
            y_clean = y[~mask_missing]

            if x_clean.empty:
                self.woe_maps[col] = woe_map
                continue

            # --- 处理非缺失值 ---
            is_numeric = pd.api.types.is_numeric_dtype(x_clean) and x_clean.nunique() > self.bins

            if is_numeric:
                try:
                    _, bins_edges = pd.qcut(x_clean, self.bins, retbins=True, duplicates='drop')
                except ValueError:
                    _, bins_edges = pd.cut(x_clean, self.bins, retbins=True, duplicates='drop')

                self.bin_edges[col] = bins_edges
                # 确保边界的唯一性，防止后续pd.cut出错
                bins_edges = sorted(list(set(bins_edges)))
                binned_x = pd.cut(x_clean, bins=bins_edges, include_lowest=True, labels=range(len(bins_edges) - 1))
                df_calc = pd.DataFrame({'binned': binned_x, 'y': y_clean})
            else:
                df_calc = pd.DataFrame({'binned': x_clean.astype(str), 'y': y_clean})

            # --- 计算WOE ---
            grouped = df_calc.groupby('binned', observed=True)['y'].agg([
                ('good', lambda y: (y == 0).sum()),
                ('bad', lambda y: (y == 1).sum())
            ])

            good_dist = (grouped['good'] + 0.5) / (grouped['good'].sum() + 1)
            bad_dist = (grouped['bad'] + 0.5) / (grouped['bad'].sum() + 1)

            grouped['woe'] = np.log(good_dist / bad_dist)

            # 将bin的woe值存入woe_map
            if is_numeric:
                # 将bin的index（0,1,2..）和woe值对应起来
                woe_dict = grouped['woe'].to_dict()
                # 将分箱的区间和woe值对应起来
                bin_intervals = pd.cut(x_clean, bins=bins_edges, include_lowest=True).cat.categories
                for i, interval in enumerate(bin_intervals):
                    woe_map[interval] = woe_dict.get(i, 0.0)
            else:
                woe_map.update(grouped['woe'].to_dict())

            self.woe_maps[col] = woe_map
        return self

    def transform(self, X):
        X_woe = pd.DataFrame(index=X.index)

        for col in X.columns:
            if col not in self.woe_maps:
                X_woe[col] = 0.0
                continue

            x_col = X[col]
            woe_map = self.woe_maps[col]

            mapped_woe = pd.Series(index=x_col.index, dtype=float)

            # --- 映射 ---
            if col in self.bin_edges:
                binned_x = pd.cut(x_col, bins=self.bin_edges[col], include_lowest=True)
                mapped_woe = binned_x.cat.categories.map(woe_map)[binned_x.cat.codes]
            else:
                mapped_woe = x_col.astype(str).map(woe_map)

            if '<missing>' in woe_map:
                mapped_woe[x_col.isna()] = woe_map['<missing>']

            X_woe[col] = mapped_woe.fillna(0.0)

        return X_woe.values