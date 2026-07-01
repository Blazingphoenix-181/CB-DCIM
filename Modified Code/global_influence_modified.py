
from pathlib import Path
import pandas as pd
import numpy as np


class GlobalInfluence:
    """
    Improved Global Influence Score (GIS) for CB-DCIM.

    GIS combines:
      - Local Influence (LI)
      - Bridge Connectivity (BC)
      - Multilayer Participation (MP)
      - Entropy-derived weights
    """

    def __init__(self,
                 normalized_csv,
                 weight_csv,
                 top_k=50):

        self.normalized_csv = normalized_csv
        self.weight_csv = weight_csv
        self.top_k = top_k

    ##################################################################

    def load(self):

        self.df = pd.read_csv(self.normalized_csv)

        weights = pd.read_csv(self.weight_csv)

        self.weights = dict(
            zip(
                weights["indicator"],
                weights["weight"]
            )
        )

        self.w_li = self.weights["local_influence"]
        self.w_bc = self.weights["bridge_connectivity"]
        self.w_mp = self.weights["multilayer_participation"]

    ##################################################################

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

    ##################################################################

    def compute(self):

        df = self.df.copy()

        li = self.normalize(df["local_influence"])
        bc = self.normalize(df["bridge_connectivity"])
        mp = self.normalize(df["multilayer_participation"])

        # Weighted linear fusion
        linear = (
            self.w_li * li +
            self.w_bc * bc +
            self.w_mp * mp
        )

        # Synergy term rewards nodes that score well across all indicators
        synergy = (
            np.sqrt(li * bc) +
            np.sqrt(li * mp) +
            np.sqrt(bc * mp)
        ) / 3.0

        # Final GIS
        df["GIS"] = (
            0.75 * linear +
            0.25 * synergy
        )

        df["GIS"] = self.normalize(df["GIS"])

        df = df.sort_values(
            "GIS",
            ascending=False
        ).reset_index(drop=True)

        df["Rank"] = df.index + 1

        self.gis_df = df

        self.topk_df = df.head(self.top_k)

    ##################################################################

    def save(self, out_dir="results"):

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        self.gis_df.to_csv(
            out / "GIS.csv",
            index=False
        )

        self.topk_df.to_csv(
            out / "TopK_Influential_Nodes.csv",
            index=False
        )

        print("=" * 60)
        print("GLOBAL INFLUENCE COMPLETED")
        print("=" * 60)
        print(f"LI Weight : {self.w_li:.4f}")
        print(f"BC Weight : {self.w_bc:.4f}")
        print(f"MP Weight : {self.w_mp:.4f}")

        print("\nTop 10 Influential Nodes")
        print(
            self.topk_df[
                ["Rank", "node", "GIS"]
            ].head(10)
        )


##################################################################

if __name__ == "__main__":

    model = GlobalInfluence(
        normalized_csv="normalized_indicators.csv",
        weight_csv="entropy_weights.csv",
        top_k=50
    )

    model.load()
    model.compute()
    model.save("results")
