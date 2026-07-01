from pathlib import Path
from itertools import combinations

import pandas as pd
import networkx as nx
from tqdm import tqdm


class MultiLayerNetwork:

    def __init__(self):
        self.layers = {}

    ####################################################
    # Load Interaction Network
    ####################################################
    def load_graph(self, csv_path, directed=False):

        df = pd.read_csv(csv_path)

        G = nx.DiGraph() if directed else nx.Graph()

        G.add_edges_from(df[['source', 'target']].values)

        self.layers["interaction"] = G

        print("="*50)
        print("Interaction Layer Loaded")
        print("="*50)
        print(f"Nodes : {G.number_of_nodes()}")
        print(f"Edges : {G.number_of_edges()}")

        return G

    ####################################################
    # Weighted Layer
    ####################################################
    def assign_interaction_weights(self):

        G = self.layers["interaction"].to_undirected()

        adjacency = {node: set(G.neighbors(node)) for node in G.nodes()}

        H = nx.Graph()

        print("\nCreating Weighted Layer...")

        for u, v in tqdm(G.edges()):

            common_neighbors = len(adjacency[u] & adjacency[v])

            H.add_edge(u, v, weight=1 + common_neighbors)

        self.layers["weighted"] = H

        return H

    ####################################################
    # Community Layer
    ####################################################
    def build_community_layer(self):

        G = self.layers["interaction"].to_undirected()

        C = nx.Graph()

        print("\nCreating Community Layer...")

        for node in tqdm(G.nodes()):

            neighbors = list(G.neighbors(node))

            for u, v in combinations(neighbors, 2):

                if C.has_edge(u, v):
                    C[u][v]["weight"] += 1
                else:
                    C.add_edge(u, v, weight=1)

        self.layers["community"] = C

        return C

    ####################################################
    # Similarity Layer (Optimized)
    ####################################################
    def build_similarity_layer(self):

        G = self.layers["interaction"].to_undirected()

        S = nx.Graph()

        print("\nCreating Similarity Layer (Jaccard)...")

        predictions = nx.jaccard_coefficient(G)

        for u, v, score in tqdm(predictions):

            if score > 0:
                S.add_edge(u, v, weight=round(score, 4))

        self.layers["similarity"] = S

        return S

    ####################################################
    # Summary
    ####################################################
    def summary(self):

        print("\n")
        print("="*60)
        print("MULTILAYER NETWORK SUMMARY")
        print("="*60)

        for name, G in self.layers.items():

            print(
                f"{name:<15}"
                f"Nodes = {G.number_of_nodes():>8}"
                f"   Edges = {G.number_of_edges():>10}"
            )

    ####################################################
    # Save Layers
    ####################################################
    def save_layers(self, output_directory):

        output_directory = Path(output_directory)

        output_directory.mkdir(parents=True, exist_ok=True)

        for layer_name, graph in self.layers.items():

            edge_list = []

            for u, v, data in graph.edges(data=True):

                edge_list.append([
                    u,
                    v,
                    data.get("weight", 1)
                ])

            pd.DataFrame(
                edge_list,
                columns=["source", "target", "weight"]
            ).to_csv(
                output_directory / f"{layer_name}.csv",
                index=False
            )

        print(f"\nAll layers saved to: {output_directory}")


####################################################
# Example Usage
####################################################

builder = MultiLayerNetwork()

builder.load_graph("datasets/soc-Epinions1_clean.csv")

builder.assign_interaction_weights()

builder.build_community_layer()

builder.build_similarity_layer()

builder.summary()

builder.save_layers("results/multilayer/soc-Epinions1_clean")