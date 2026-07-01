
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from scipy.stats import kendalltau, spearmanr
    SCIPY = True
except ImportError:
    SCIPY = False


class Evaluation:
    """
    Evaluation module for the improved CB-DCIM framework.

    Inputs
    ------
    GIS.csv
    TopK_Influential_Nodes.csv
    community_labels.csv
    node_average_spread.csv
    average_spread.csv
    """

    def __init__(self,
                 gis_csv,
                 topk_csv,
                 community_csv,
                 node_spread_csv,
                 summary_csv):

        self.gis_csv = gis_csv
        self.topk_csv = topk_csv
        self.community_csv = community_csv
        self.node_spread_csv = node_spread_csv
        self.summary_csv = summary_csv

    ##################################################################

    def load(self):

        self.gis = pd.read_csv(self.gis_csv)
        self.topk = pd.read_csv(self.topk_csv)
        self.community = pd.read_csv(self.community_csv)
        self.node_spread = pd.read_csv(self.node_spread_csv)
        self.summary = pd.read_csv(self.summary_csv)

    ##################################################################

    def final_spread_size(self):

        if "average_final_spread" in self.summary.columns:
            return float(self.summary.loc[0, "average_final_spread"])

        return np.nan

    ##################################################################

    def ranking_metrics(self):

        gis = self.gis[["node", "GIS"]].copy()

        spread_col = None
        for c in self.node_spread.columns:
            if "spread" in c.lower():
                spread_col = c
                break

        if spread_col is None:
            raise ValueError("No spread column found in node_average_spread.csv")

        sir = self.node_spread[["node", spread_col]].copy()

        merged = gis.merge(sir, on="node", how="inner")

        if merged.empty:
            raise ValueError("No common nodes between GIS and node spread files.")

        merged["GIS_rank"] = merged["GIS"].rank(
            ascending=False,
            method="average"
        )

        merged["SIR_rank"] = merged[spread_col].rank(
            ascending=False,
            method="average"
        )

        if SCIPY:
            tau, _ = kendalltau(
                merged["GIS_rank"],
                merged["SIR_rank"]
            )

            rho, _ = spearmanr(
                merged["GIS_rank"],
                merged["SIR_rank"]
            )

            if pd.isna(tau):
                tau = 0.0

            if pd.isna(rho):
                rho = 0.0
        else:
            tau = np.nan
            rho = np.nan

        return tau, rho

    ##################################################################

    def community_coverage_ratio(self):

        merged = self.topk.merge(
            self.community,
            on="node",
            how="inner"
        )

        covered = merged["community"].nunique()
        total = self.community["community"].nunique()

        return covered / total if total else 0.0

    ##################################################################

    def execution_time(self):

        if "runtime_seconds" in self.summary.columns:
            return float(self.summary.loc[0, "runtime_seconds"])

        return np.nan

    ##################################################################

    def memory_usage(self):

        if "peak_memory_mb" in self.summary.columns:
            return float(self.summary.loc[0, "peak_memory_mb"])

        return np.nan

    ##################################################################

    def evaluate(self):

        tau, rho = self.ranking_metrics()

        self.result = pd.DataFrame([{

            "Final Spread Size":
                round(self.final_spread_size(), 6),

            "Kendall Tau":
                round(float(tau), 6),

            "Spearman Rho":
                round(float(rho), 6),

            "Community Coverage Ratio":
                round(self.community_coverage_ratio(), 6),

            "Execution Time (s)":
                round(self.execution_time(), 6)
                if not pd.isna(self.execution_time())
                else np.nan,

            "Peak Memory (MB)":
                round(self.memory_usage(), 6)
                if not pd.isna(self.memory_usage())
                else np.nan

        }])

        return self.result

    ##################################################################

    def save(self, out_csv="results/Evaluation.csv"):

        if not hasattr(self, "result"):
            self.evaluate()

        out = Path(out_csv)
        out.parent.mkdir(parents=True, exist_ok=True)

        self.result.to_csv(out, index=False)

        print("=" * 60)
        print("CB-DCIM EVALUATION COMPLETED")
        print("=" * 60)
        print(self.result)


##################################################################

if __name__ == "__main__":

    model = Evaluation(

        "GIS.csv",

        "TopK_Influential_Nodes.csv",

        "community_labels.csv",

        "node_average_spread.csv",

        "average_spread.csv"

    )

    model.load()
    model.evaluate()
    model.save("Evaluation.csv")
