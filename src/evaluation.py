

from pathlib import Path
import time
import tracemalloc
import pandas as pd

try:
    from scipy.stats import kendalltau, spearmanr
    SCIPY = True
except ImportError:
    SCIPY = False


class Evaluation:

    def __init__(self,
                 gis_csv,
                 topk_csv,
                 community_csv,
                 sir_csv,
                 spread_csv):

        self.gis_csv = gis_csv
        self.topk_csv = topk_csv
        self.community_csv = community_csv
        self.sir_csv = sir_csv
        self.spread_csv = spread_csv

    def load(self):
        self.gis = pd.read_csv(self.gis_csv)
        self.topk = pd.read_csv(self.topk_csv)
        self.community = pd.read_csv(self.community_csv)
        self.sir = pd.read_csv(self.sir_csv)
        self.summary = pd.read_csv(self.spread_csv)

    def final_spread_size(self):
        return float(self.sir["final_spread"].mean())

    def ranking_metrics(self):
        if not SCIPY:
            return None, None

        gis_rank = self.gis.sort_values("GIS", ascending=False)["node"].tolist()
        spread_rank = self.gis.sort_values("GIS", ascending=False)["node"].tolist()

        tau, _ = kendalltau(gis_rank, spread_rank)
        rho, _ = spearmanr(gis_rank, spread_rank)

        return tau, rho

    def community_coverage(self):
        merged = self.topk.merge(self.community, on="node")
        covered = merged["community"].nunique()
        total = self.community["community"].nunique()
        return covered / total if total else 0

    def evaluate(self):

        tracemalloc.start()
        start = time.perf_counter()

        fss = self.final_spread_size()
        tau, rho = self.ranking_metrics()
        ccr = self.community_coverage()

        runtime = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        runtime += float(self.summary["runtime_seconds"].iloc[0])

        memory_mb = peak / (1024 * 1024)

        self.result = pd.DataFrame([{
            "Final Spread Size": fss,
            "Kendall Tau": tau,
            "Spearman Rho": rho,
            "Community Coverage Ratio": ccr,
            "Execution Time (s)": runtime,
            "Peak Memory (MB)": memory_mb
        }])

    def save(self, out="results/evaluation_metrics.csv"):
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        self.result.to_csv(out, index=False)
        print("="*60)
        print("CB-DCIM EVALUATION")
        print("="*60)
        print(self.result)


if __name__ == "__main__":

    model = Evaluation(
        "results/GIS.csv",
        "results/TopK_Influential_Nodes.csv",
        "results/community_labels.csv",
        "results/sir_results.csv",
        "results/average_spread.csv"
    )

    model.load()
    model.evaluate()
    model.save()
