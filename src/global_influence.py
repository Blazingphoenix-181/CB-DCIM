
from pathlib import Path
import pandas as pd


class GlobalInfluence:

    def __init__(self,
                 normalized_csv,
                 weight_csv,
                 top_k=50):

        self.normalized_csv = normalized_csv
        self.weight_csv = weight_csv
        self.top_k = top_k

    def load(self):
        self.df = pd.read_csv(self.normalized_csv)
        w = pd.read_csv(self.weight_csv)

        self.weights = dict(zip(w["indicator"], w["weight"]))

        self.w_li = self.weights["local_influence"]
        self.w_bc = self.weights["bridge_connectivity"]
        self.w_mp = self.weights["multilayer_participation"]

    def compute(self):

        df = self.df.copy()

        df["GIS"] = (
            self.w_li * df["local_influence"] +
            self.w_bc * df["bridge_connectivity"] +
            self.w_mp * df["multilayer_participation"]
        )

        df = df.sort_values("GIS", ascending=False).reset_index(drop=True)
        df["Rank"] = df.index + 1

        self.gis_df = df
        self.topk_df = df.head(self.top_k)

    def save(self, out_dir="results"):

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        self.gis_df.to_csv(out / "GIS.csv", index=False)
        self.topk_df.to_csv(out / "TopK_Influential_Nodes.csv", index=False)

        print("=" * 60)
        print("GLOBAL INFLUENCE SCORE (GIS) COMPLETED")
        print("=" * 60)
        print(f"Weights Used:")
        print(f"  LI : {self.w_li:.6f}")
        print(f"  BC : {self.w_bc:.6f}")
        print(f"  MP : {self.w_mp:.6f}")
        print("\nTop 10 Influential Nodes")
        print(self.topk_df[["Rank","node","GIS"]].head(10))


if __name__ == "__main__":

    model = GlobalInfluence(
        normalized_csv=r"D:\Projects\Social Network Analysis\Paper\results\multilayer\Wiki-Vote_clean\normalized_indicators.csv",
        weight_csv=r"D:\Projects\Social Network Analysis\Paper\results\multilayer\Wiki-Vote_clean\entropy_weights.csv",
        top_k=50
    )

    model.load()
    model.compute()
    model.save()
