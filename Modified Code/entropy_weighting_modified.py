
from pathlib import Path
import numpy as np
import pandas as pd


class EntropyWeighting:
    """
    Improved Entropy Weighting for CB-DCIM.

    Features
    --------
    - Robust min-max normalization
    - Entropy Weight Method (EWM)
    - Automatic feature merging
    - Outputs:
        merged_indicators.csv
        normalized_indicators.csv
        entropy_weights.csv
    """

    def __init__(self, li_csv, bc_csv, mp_csv):
        self.li_csv = Path(li_csv)
        self.bc_csv = Path(bc_csv)
        self.mp_csv = Path(mp_csv)

    ######################################################################

    def load(self):

        li = pd.read_csv(self.li_csv)
        bc = pd.read_csv(self.bc_csv)
        mp = pd.read_csv(self.mp_csv)

        self.df = (
            li[["node", "local_influence"]]
            .merge(
                bc[["node", "bridge_connectivity"]],
                on="node",
                how="inner"
            )
            .merge(
                mp[["node", "multilayer_participation"]],
                on="node",
                how="inner"
            )
        )

        if self.df.empty:
            raise ValueError("Merged dataframe is empty.")

    ######################################################################

    @staticmethod
    def normalize(series):

        mn = series.min()
        mx = series.max()

        if mx == mn:
            return pd.Series(
                np.ones(len(series)),
                index=series.index
            )

        return (series - mn) / (mx - mn)

    ######################################################################

    def normalize_indicators(self):

        self.norm = self.df.copy()

        cols = [
            "local_influence",
            "bridge_connectivity",
            "multilayer_participation"
        ]

        for col in cols:
            self.norm[col] = self.normalize(
                self.norm[col]
            )

    ######################################################################

    def compute(self):

        cols = [
            "local_influence",
            "bridge_connectivity",
            "multilayer_participation"
        ]

        X = self.norm[cols].values

        eps = 1e-12

        # Probability matrix
        P = (X + eps) / (X + eps).sum(axis=0)

        n = len(self.norm)

        entropy = -(
            P * np.log(P)
        ).sum(axis=0) / np.log(n)

        diversification = 1 - entropy

        weights = diversification / diversification.sum()

        self.weights = pd.DataFrame({

            "indicator": cols,

            "entropy": entropy,

            "diversification": diversification,

            "weight": weights

        })

    ######################################################################

    def save(self, out_dir="results"):

        out = Path(out_dir)

        out.mkdir(
            parents=True,
            exist_ok=True
        )

        self.df.to_csv(
            out / "merged_indicators.csv",
            index=False
        )

        self.norm.to_csv(
            out / "normalized_indicators.csv",
            index=False
        )

        self.weights.to_csv(
            out / "entropy_weights.csv",
            index=False
        )

        print("=" * 60)
        print("ENTROPY WEIGHTING COMPLETED")
        print("=" * 60)
        print(self.weights)


######################################################################

if __name__ == "__main__":

    model = EntropyWeighting(

        "LI.csv",

        "BC.csv",

        "MP.csv"

    )

    model.load()

    model.normalize_indicators()

    model.compute()

    model.save("results")
