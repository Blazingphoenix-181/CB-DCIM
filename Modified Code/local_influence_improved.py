
from pathlib import Path
import pandas as pd
import networkx as nx
import numpy as np


class LocalInfluence:
    """
    Improved Local Influence module for CB-DCIM.

    Local Influence combines:
      1. Weighted node strength
      2. Mixed Degree Decomposition (MDD)
      3. Community-aware weighted degree
    """

    def __init__(self, weighted_csv, community_csv, alpha=0.6):
        self.weighted_csv = weighted_csv
        self.community_csv = community_csv
        self.alpha = alpha

    def load(self):
        edges = pd.read_csv(self.weighted_csv)
        labels = pd.read_csv(self.community_csv)

        if "weight" not in edges.columns:
            edges["weight"] = 1.0

        self.community = dict(zip(labels["node"], labels["community"]))

        self.G = nx.Graph()

        for _, r in edges.iterrows():
            self.G.add_edge(
                int(r["source"]),
                int(r["target"]),
                weight=float(r["weight"])
            )

    def weighted_strength(self):
        return {
            n: sum(data["weight"] for _, _, data in self.G.edges(n, data=True))
            for n in self.G.nodes()
        }

    def weighted_mdd(self, lam=0.7):
        mdd = {}

        for node in self.G.nodes():

            kin = 0.0
            kout = 0.0

            for nbr in self.G.neighbors(node):

                w = self.G[node][nbr]["weight"]

                if self.community[node] == self.community[nbr]:
                    kin += w
                else:
                    kout += w

            mdd[node] = kin + lam * kout

        return mdd

    @staticmethod
    def normalize(values):

        vals = np.array(list(values.values()), dtype=float)

        mn = vals.min()
        mx = vals.max()

        if mx == mn:
            return {k: 1.0 for k in values}

        return {
            k: (v - mn) / (mx - mn)
            for k, v in values.items()
        }

    def compute(self):

        ws = self.weighted_strength()
        mdd = self.weighted_mdd()

        nws = self.normalize(ws)
        nmdd = self.normalize(mdd)

        rows = []

        for node in sorted(self.G.nodes()):

            li = (
                self.alpha * nws[node]
                + (1 - self.alpha) * nmdd[node]
            )

            rows.append([
                node,
                self.community[node],
                round(ws[node], 6),
                round(mdd[node], 6),
                round(nws[node], 6),
                round(nmdd[node], 6),
                round(li, 6)
            ])

        df = pd.DataFrame(
            rows,
            columns=[
                "node",
                "community",
                "weighted_strength",
                "weighted_mdd",
                "norm_strength",
                "norm_mdd",
                "local_influence"
            ]
        )

        df.sort_values(
            "local_influence",
            ascending=False,
            inplace=True
        )

        df.reset_index(drop=True, inplace=True)

        return df

    def save(self, output="results/LI.csv"):

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)

        df = self.compute()

        df.to_csv(output, index=False)

        print("=" * 60)
        print("LOCAL INFLUENCE COMPLETED")
        print("=" * 60)
        print(df.head(10))
        print("\nSaved:", output)


if __name__ == "__main__":

    model = LocalInfluence(
        weighted_csv="weighted.csv",
        community_csv="community_labels.csv",
        alpha=0.6
    )

    model.load()
    model.save("LI.csv")
