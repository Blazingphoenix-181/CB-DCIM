

from pathlib import Path
import random
import time
import pandas as pd
import networkx as nx


class SIRSimulation:

    def __init__(self,
                 graph_csv,
                 topk_csv,
                 beta=0.3,
                 mu=0.2,
                 top_k=50,
                 simulations=100):

        self.graph_csv = graph_csv
        self.topk_csv = topk_csv
        self.beta = beta          # infection probability
        self.mu = mu              # recovery probability
        self.top_k = top_k
        self.simulations = simulations

    def load(self):
        edges = pd.read_csv(self.graph_csv)

        self.G = nx.Graph()

        if "weight" not in edges.columns:
            edges["weight"] = 1.0

        for _, r in edges.iterrows():
            self.G.add_edge(
                int(r["source"]),
                int(r["target"]),
                weight=float(r["weight"])
            )

        top = pd.read_csv(self.topk_csv)
        self.seed_nodes = list(top.head(self.top_k)["node"])

    def run_once(self):

        susceptible = set(self.G.nodes())
        infected = set(self.seed_nodes)
        recovered = set()

        susceptible -= infected

        t = 0
        curve = []

        while infected:

            curve.append([t, len(infected)])

            new_inf = set()
            new_rec = set()

            for node in infected:

                for nbr in self.G.neighbors(node):

                    if nbr in susceptible:

                        if random.random() <= self.beta:
                            new_inf.add(nbr)

                if random.random() <= self.mu:
                    new_rec.add(node)

            infected |= new_inf
            infected -= new_rec

            susceptible -= new_inf
            recovered |= new_rec

            t += 1

        final_spread = len(recovered) / self.G.number_of_nodes()

        return final_spread, curve

    def simulate(self):

        spreads = []
        all_curves = []

        start = time.time()

        for i in range(self.simulations):
            spread, curve = self.run_once()
            spreads.append(spread)

            for t, inf in curve:
                all_curves.append([i, t, inf])

        end = time.time()

        self.avg_spread = sum(spreads) / len(spreads)

        self.runtime = end - start

        self.spread_df = pd.DataFrame({
            "simulation": list(range(self.simulations)),
            "final_spread": spreads
        })

        self.curve_df = pd.DataFrame(
            all_curves,
            columns=["simulation", "time", "infected"]
        )

        self.summary_df = pd.DataFrame([{
            "top_k": self.top_k,
            "beta": self.beta,
            "mu": self.mu,
            "simulations": self.simulations,
            "average_final_spread": self.avg_spread,
            "runtime_seconds": self.runtime
        }])

    def save(self, out_dir="results"):

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        self.spread_df.to_csv(out/"sir_results.csv", index=False)
        self.curve_df.to_csv(out/"infection_curve.csv", index=False)
        self.summary_df.to_csv(out/"average_spread.csv", index=False)

        print("="*60)
        print("SIR SIMULATION COMPLETED")
        print("="*60)
        print(self.summary_df)


if __name__ == "__main__":

    sir = SIRSimulation(
        graph_csv="results/multilayer/weighted.csv",
        topk_csv="results/TopK_Influential_Nodes.csv",
        beta=0.3,
        mu=0.2,
        top_k=50,
        simulations=100
    )

    sir.load()
    sir.simulate()
    sir.save()
