
from pathlib import Path
import pandas as pd
import networkx as nx
import numpy as np


class MultilayerParticipation:
    """
    Improved Multilayer Participation for CB-DCIM.

    Features:
    - Weighted participation coefficient
    - Layer entropy
    - Degree-aware participation
    """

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

    ######################################################################

    def _load_graph(self, path):

        df = pd.read_csv(path)

        if "weight" not in df.columns:
            df["weight"] = 1.0

        G = nx.Graph()

        for _, r in df.iterrows():

            G.add_edge(
                int(r["source"]),
                int(r["target"]),
                weight=float(r["weight"])
            )

        return G

    ######################################################################

    def load(self):

        for layer, file in self.files.items():
            self.graphs[layer] = self._load_graph(file)

    ######################################################################

    @staticmethod
    def normalize(series):

        mn = series.min()
        mx = series.max()

        if mx == mn:
            return pd.Series(np.ones(len(series)), index=series.index)

        return (series - mn) / (mx - mn)

    ######################################################################

    def compute(self):

        all_nodes = set()

        for G in self.graphs.values():
            all_nodes.update(G.nodes())

        rows = []

        for node in sorted(all_nodes):

            layer_strength = {}

            total_strength = 0.0

            for layer, G in self.graphs.items():

                if node in G:

                    s = sum(
                        d["weight"]
                        for _, _, d in G.edges(node, data=True)
                    )

                else:
                    s = 0.0

                layer_strength[layer] = s
                total_strength += s

            if total_strength == 0:

                participation = 0.0
                entropy = 0.0

            else:

                probs = np.array(
                    [v / total_strength for v in layer_strength.values()]
                )

                participation = 1 - np.sum(probs ** 2)

                entropy = -np.sum(
                    probs * np.log(probs + 1e-12)
                ) / np.log(len(layer_strength))

            rows.append({

                "node": node,

                "interaction_strength":
                    layer_strength["interaction"],

                "weighted_strength":
                    layer_strength["weighted"],

                "similarity_strength":
                    layer_strength["similarity"],

                "community_strength":
                    layer_strength["community"],

                "total_strength":
                    total_strength,

                "participation":
                    participation,

                "layer_entropy":
                    entropy

            })

        df = pd.DataFrame(rows)

        df["norm_strength"] = self.normalize(df["total_strength"])

        df["multilayer_participation"] = (
            0.4 * df["participation"] +
            0.3 * df["layer_entropy"] +
            0.3 * df["norm_strength"]
        )

        df = df.sort_values(
            "multilayer_participation",
            ascending=False
        ).reset_index(drop=True)

        return df

    ######################################################################

    def save(self, output="results/MP.csv"):

        output = Path(output)

        output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        df = self.compute()

        df.to_csv(output, index=False)

        print("=" * 60)
        print("MULTILAYER PARTICIPATION COMPLETED")
        print("=" * 60)
        print(df.head(10))
        print("\nSaved:", output)


##########################################################################

if __name__ == "__main__":

    model = MultilayerParticipation(

        "interaction.csv",

        "weighted.csv",

        "similarity.csv",

        "community.csv"

    )

    model.load()

    model.save("MP.csv")
