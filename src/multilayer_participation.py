

from pathlib import Path
import pandas as pd
import networkx as nx


class MultilayerParticipation:

    def __init__(self,
                 interaction_csv,
                 weighted_csv,
                 similarity_csv,
                 community_csv):

        self.files = {
            "interaction": interaction_csv,
            "weighted": weighted_csv,
            "similarity": similarity_csv,
            "community": community_csv
        }

        self.graphs = {}

    def _load_graph(self, path):
        df = pd.read_csv(path)
        G = nx.Graph()

        if "weight" not in df.columns:
            df["weight"] = 1.0

        for _, r in df.iterrows():
            G.add_edge(
                r["source"],
                r["target"],
                weight=float(r["weight"])
            )
        return G

    def load(self):
        for layer, file in self.files.items():
            self.graphs[layer] = self._load_graph(file)

    def compute(self):

        all_nodes = set()
        for G in self.graphs.values():
            all_nodes.update(G.nodes())

        rows = []

        for node in sorted(all_nodes):

            layer_degree = {}

            total_degree = 0

            for layer, G in self.graphs.items():

                if node in G:
                    d = G.degree(node)
                else:
                    d = 0

                layer_degree[layer] = d
                total_degree += d

            if total_degree == 0:
                mp = 0.0
            else:
                mp = 1 - sum(
                    (d / total_degree) ** 2
                    for d in layer_degree.values()
                )

            rows.append([
                node,
                layer_degree["interaction"],
                layer_degree["weighted"],
                layer_degree["similarity"],
                layer_degree["community"],
                total_degree,
                round(mp, 6)
            ])

        return pd.DataFrame(
            rows,
            columns=[
                "node",
                "interaction_degree",
                "weighted_degree",
                "similarity_degree",
                "community_degree",
                "total_degree",
                "multilayer_participation"
            ]
        )

    def save(self, output="results/MP.csv"):

        Path(output).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        df = self.compute()

        df.to_csv(output, index=False)

        print("=" * 60)
        print("MULTILAYER PARTICIPATION COMPLETED")
        print("=" * 60)
        print(df.head())
        print("\nSaved:", output)


if __name__ == "__main__":

    model = MultilayerParticipation(
        "results/multilayer/interaction.csv",
        "results/multilayer/weighted.csv",
        "results/multilayer/similarity.csv",
        "results/multilayer/community.csv"
    )

    model.load()

    model.save()
