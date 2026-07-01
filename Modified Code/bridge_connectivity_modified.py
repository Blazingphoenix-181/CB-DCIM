
from pathlib import Path
import pandas as pd
import networkx as nx


class BridgeConnectivity:
    """
    Improved Bridge Connectivity for CB-DCIM.

    Combines:
      - Weighted bridge ratio
      - Inter-community edge weights
      - Betweenness centrality
    """

    def __init__(self, weighted_csv, community_csv, alpha=0.7):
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

    @staticmethod
    def normalize(values):
        vals = list(values.values())
        mn = min(vals)
        mx = max(vals)

        if mx == mn:
            return {k: 1.0 for k in values}

        return {k: (v - mn) / (mx - mn) for k, v in values.items()}

    def compute(self):

        bet = nx.betweenness_centrality(
            self.G,
            weight="weight",
            normalized=True
        )

        bet = self.normalize(bet)

        rows = []

        for node in self.G.nodes():

            total_weight = 0.0
            intra_weight = 0.0
            inter_weight = 0.0

            for nbr in self.G.neighbors(node):

                w = self.G[node][nbr]["weight"]

                total_weight += w

                if self.community[node] == self.community[nbr]:
                    intra_weight += w
                else:
                    inter_weight += w

            if total_weight == 0:
                bridge_ratio = 0.0
            else:
                bridge_ratio = inter_weight / total_weight

            bc = (
                self.alpha * bridge_ratio +
                (1 - self.alpha) * bet[node]
            )

            rows.append([
                node,
                self.community[node],
                round(total_weight, 6),
                round(intra_weight, 6),
                round(inter_weight, 6),
                round(bridge_ratio, 6),
                round(bet[node], 6),
                round(bc, 6)
            ])

        df = pd.DataFrame(
            rows,
            columns=[
                "node",
                "community",
                "total_weight",
                "intra_weight",
                "inter_weight",
                "bridge_ratio",
                "betweenness",
                "bridge_connectivity"
            ]
        )

        df.sort_values(
            "bridge_connectivity",
            ascending=False,
            inplace=True
        )

        df.reset_index(drop=True, inplace=True)

        return df

    def save(self, output="results/BC.csv"):

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)

        df = self.compute()

        df.to_csv(output, index=False)

        print("=" * 60)
        print("BRIDGE CONNECTIVITY COMPLETED")
        print("=" * 60)
        print(df.head(10))
        print("\nSaved:", output)


if __name__ == "__main__":

    model = BridgeConnectivity(
        weighted_csv="weighted.csv",
        community_csv="community_labels.csv",
        alpha=0.7
    )

    model.load()
    model.save("BC.csv")
