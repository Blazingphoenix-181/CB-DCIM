
from pathlib import Path
import pandas as pd
import networkx as nx


SUPPORTED = {".txt", ".csv", ".edges", ".edgelist", ".tsv"}


def load_dataset(path):
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED:
        raise ValueError(f"Unsupported format: {path.suffix}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        if len(df.columns) < 2:
            raise ValueError("CSV must contain at least two columns.")
        df = df.iloc[:, :2]
        df.columns = ["source", "target"]
    else:
        df = pd.read_csv(
            path,
            sep=r"\s+",
            comment="#",
            header=None,
            engine="python"
        )
        df = df.iloc[:, :2]
        df.columns = ["source", "target"]

    return df


def remove_duplicates(df):
    return df.drop_duplicates()


def remove_self_loops(df):
    return df[df["source"] != df["target"]].copy()


def normalize_node_ids(df):
    nodes = pd.unique(pd.concat([df["source"], df["target"]]))
    mapping = {old: i for i, old in enumerate(nodes)}
    df["source"] = df["source"].map(mapping)
    df["target"] = df["target"].map(mapping)
    return df, mapping


def build_graph(df, directed=False):
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_edges_from(df[["source", "target"]].itertuples(index=False, name=None))
    return G


def remove_isolated_nodes(G):
    G.remove_nodes_from(list(nx.isolates(G)))
    return G


def graph_statistics(G):
    stats = {
        "Nodes": G.number_of_nodes(),
        "Edges": G.number_of_edges(),
        "Density": nx.density(G),
        "Average Degree":
            sum(dict(G.degree()).values()) / G.number_of_nodes()
            if G.number_of_nodes() else 0,
        "Connected Components":
            nx.number_connected_components(G)
            if not G.is_directed()
            else nx.number_weakly_connected_components(G),
    }

    try:
        stats["Average Clustering"] = nx.average_clustering(G.to_undirected())
    except Exception:
        stats["Average Clustering"] = 0

    return stats


def save_clean_graph(G, output_csv):
    edges = pd.DataFrame(G.edges(), columns=["source", "target"])
    edges.to_csv(output_csv, index=False)


def preprocess(input_file,
               output_csv,
               directed=False):

    print("=" * 60)
    print("Loading Dataset")
    print("=" * 60)

    df = load_dataset(input_file)

    print(f"Original Edges : {len(df)}")

    df = remove_duplicates(df)
    df = remove_self_loops(df)
    df, mapping = normalize_node_ids(df)

    G = build_graph(df, directed)

    G = remove_isolated_nodes(G)

    stats = graph_statistics(G)

    save_clean_graph(G, output_csv)

    print("\nGraph Statistics")
    print("-" * 40)
    for k, v in stats.items():
        print(f"{k:25}: {v}")

    print(f"\nClean dataset saved to: {output_csv}")

    return G, stats, mapping


if __name__ == "__main__":

    INPUT = "datasets\Wiki-Vote.txt"
    OUTPUT = "datasets\Wiki-Vote_clean.csv"

    preprocess(INPUT, OUTPUT)
