from pathlib import Path
import pandas as pd
import networkx as nx

try:
    import igraph as ig
    import leidenalg
    LEIDEN = True
except ImportError:
    LEIDEN = False


class CommunityDetection:

    def __init__(self, graph):
        self.G = graph
        self.communities = []
        self.labels = {}

    def detect(self):
        if LEIDEN:
            mapping = {n:i for i,n in enumerate(self.G.nodes())}
            inv = {i:n for n,i in mapping.items()}
            edges = [(mapping[u], mapping[v]) for u,v in self.G.edges()]
            g = ig.Graph(edges=edges, directed=False)
            part = leidenalg.find_partition(
                g,
                leidenalg.ModularityVertexPartition
            )
            for cid, comm in enumerate(part):
                nodes = [inv[i] for i in comm]
                self.communities.append(nodes)
                for n in nodes:
                    self.labels[n] = cid
        else:
            comms = nx.community.greedy_modularity_communities(self.G)
            for cid, comm in enumerate(comms):
                nodes = list(comm)
                self.communities.append(nodes)
                for n in nodes:
                    self.labels[n] = cid

        return self.labels

    def build_community_graph(self):
        CG = nx.Graph()

        for cid, nodes in enumerate(self.communities):
            cname = f"Community_{cid}"
            CG.add_node(cname, node_type="community")

            for n in nodes:
                CG.add_node(n, node_type="user")
                CG.add_edge(
                    n,
                    cname,
                    relation="belongs_to",
                    weight=1.0
                )

        return CG

    def save(self, out_dir="results"):

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        label_df = pd.DataFrame(
            sorted(self.labels.items()),
            columns=["node", "community"]
        )
        label_df.to_csv(out/"community_labels.csv", index=False)

        summary = []
        for cid, nodes in enumerate(self.communities):
            summary.append({
                "community": cid,
                "nodes": len(nodes)
            })

        pd.DataFrame(summary).to_csv(
            out/"community_summary.csv",
            index=False
        )

        CG = self.build_community_graph()
        nx.write_gpickle(CG, out/"community_graph.pkl")

        print("Community labels saved.")
        print("Community graph saved.")

    def statistics(self):
        print("="*50)
        print("COMMUNITY DETECTION SUMMARY")
        print("="*50)
        print("Total Communities :", len(self.communities))
        if self.communities:
            sizes = [len(c) for c in self.communities]
            print("Largest Community:", max(sizes))
            print("Smallest Community:", min(sizes))
            print("Average Size     :", round(sum(sizes)/len(sizes),2))


if __name__ == "__main__":

    G = nx.read_gpickle("results/weighted_graph.pkl")

    detector = CommunityDetection(G)

    detector.detect()

    detector.statistics()

    detector.save("results")
