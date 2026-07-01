
from pathlib import Path
import pandas as pd
import networkx as nx


class BridgeConnectivity:

    def __init__(self, weighted_csv, community_csv):
        self.weighted_csv = weighted_csv
        self.community_csv = community_csv

    def load(self):
        edges = pd.read_csv(self.weighted_csv)
        labels = pd.read_csv(self.community_csv)

        self.community = dict(zip(labels["node"], labels["community"]))

        self.G = nx.Graph()

        if "weight" not in edges.columns:
            edges["weight"] = 1.0

        for _, row in edges.iterrows():
            self.G.add_edge(
                int(row["source"]),
                int(row["target"]),
                weight=float(row["weight"])
            )

    def compute(self):

        results = []

        for node in self.G.nodes():

            total_links = self.G.degree(node)

            inter_links = 0
            intra_links = 0

            for nbr in self.G.neighbors(node):

                if self.community[node] == self.community[nbr]:
                    intra_links += 1
                else:
                    inter_links += 1

            if total_links == 0:
                bc = 0.0
            else:
                bc = inter_links / total_links

            results.append([
                node,
                self.community[node],
                total_links,
                intra_links,
                inter_links,
                round(bc, 6)
            ])

        df = pd.DataFrame(
            results,
            columns=[
                "node",
                "community",
                "total_links",
                "intra_links",
                "inter_links",
                "bridge_connectivity"
            ]
        )

        return df.sort_values(
            "bridge_connectivity",
            ascending=False
        )

    def save(self, output="results/BC.csv"):

        Path(output).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        df = self.compute()

        df.to_csv(output, index=False)

        print("="*50)
        print("Bridge Connectivity Completed")
        print("="*50)
        print(df.head(10))
        print("\nSaved:", output)


if __name__ == "__main__":

    model = BridgeConnectivity(
        weighted_csv="results/multilayer/weighted.csv",
        community_csv="results/community_labels.csv"
    )

    model.load()

    model.save()
