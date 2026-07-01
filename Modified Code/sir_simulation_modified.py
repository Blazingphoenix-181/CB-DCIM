
from pathlib import Path
import random
import time
import tracemalloc
import pandas as pd
import networkx as nx


class SIRSimulation:
    """
    Improved SIR Simulation for CB-DCIM.

    Produces:
      - sir_results.csv (Top-K seed-set simulations)
      - average_spread.csv (FSS summary)
      - infection_curve.csv
      - node_sir_results.csv (per-node simulations)
      - node_average_spread.csv (for Kendall/Spearman)
    """

    def __init__(self,
                 graph_csv,
                 topk_csv,
                 beta=0.30,
                 mu=0.20,
                 top_k=50,
                 simulations=100):

        self.graph_csv = graph_csv
        self.topk_csv = topk_csv
        self.beta = beta
        self.mu = mu
        self.top_k = top_k
        self.simulations = simulations

    ##################################################################

    def load(self):

        edges = pd.read_csv(self.graph_csv)

        if "weight" not in edges.columns:
            edges["weight"] = 1.0

        self.G = nx.Graph()

        for _, r in edges.iterrows():
            self.G.add_edge(
                int(r["source"]),
                int(r["target"]),
                weight=float(r["weight"])
            )

        top = pd.read_csv(self.topk_csv)
        self.seed_nodes = top.head(self.top_k)["node"].tolist()

    ##################################################################

    def run_once(self, seeds):

        susceptible = set(self.G.nodes())
        infected = set(seeds)
        recovered = set()

        susceptible -= infected

        curve = []
        t = 0

        while infected:

            curve.append([t, len(infected)])

            new_inf = set()
            new_rec = set()

            for node in infected:

                for nbr in self.G.neighbors(node):

                    if nbr not in susceptible:
                        continue

                    w = self.G[node][nbr].get("weight", 1.0)

                    p = min(1.0, self.beta * w)

                    if random.random() <= p:
                        new_inf.add(nbr)

                if random.random() <= self.mu:
                    new_rec.add(node)

            infected |= new_inf
            infected -= new_rec

            susceptible -= new_inf
            recovered |= new_rec

            t += 1

        spread = len(recovered) / self.G.number_of_nodes()

        return spread, curve

    ##################################################################

    def seedset_experiment(self):

        spreads = []
        curves = []

        tracemalloc.start()
        start = time.time()

        for sim in range(self.simulations):

            spread, curve = self.run_once(self.seed_nodes)

            spreads.append(spread)

            for t, inf in curve:
                curves.append([sim, t, inf])

        end = time.time()

        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.seed_results = pd.DataFrame({
            "simulation": range(self.simulations),
            "final_spread": spreads
        })

        self.curve_df = pd.DataFrame(
            curves,
            columns=["simulation", "time", "infected"]
        )

        self.summary = pd.DataFrame([{
            "top_k": self.top_k,
            "beta": self.beta,
            "mu": self.mu,
            "simulations": self.simulations,
            "average_final_spread": sum(spreads)/len(spreads),
            "runtime_seconds": end-start,
            "peak_memory_mb": peak/(1024*1024)
        }])

    ##################################################################

    def nodewise_experiment(self):

        rows = []
        avg_rows = []

        for node in self.seed_nodes:

            spreads = []

            for sim in range(self.simulations):

                spread, _ = self.run_once([node])

                spreads.append(spread)

                rows.append({
                    "node": node,
                    "simulation": sim,
                    "final_spread": spread
                })

            avg_rows.append({
                "node": node,
                "average_spread": sum(spreads)/len(spreads)
            })

        self.node_results = pd.DataFrame(rows)

        self.node_average = pd.DataFrame(avg_rows)

    ##################################################################

    def simulate(self):

        self.seedset_experiment()
        self.nodewise_experiment()

    ##################################################################

    def save(self, out_dir="results"):

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        self.seed_results.to_csv(out/"sir_results.csv", index=False)
        self.summary.to_csv(out/"average_spread.csv", index=False)
        self.curve_df.to_csv(out/"infection_curve.csv", index=False)
        self.node_results.to_csv(out/"node_sir_results.csv", index=False)
        self.node_average.to_csv(out/"node_average_spread.csv", index=False)

        print("="*60)
        print("SIR SIMULATION COMPLETED")
        print("="*60)
        print(self.summary)
        print("\nTop Node Spreaders")
        print(self.node_average.sort_values(
            "average_spread",
            ascending=False
        ).head(10))


##################################################################

if __name__ == "__main__":

    sir = SIRSimulation(
        graph_csv="weighted.csv",
        topk_csv="TopK_Influential_Nodes.csv",
        beta=0.30,
        mu=0.20,
        top_k=50,
        simulations=100
    )

    sir.load()
    sir.simulate()
    sir.save("results")
