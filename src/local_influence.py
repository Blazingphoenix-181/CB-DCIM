

from pathlib import Path
import pandas as pd
import networkx as nx
import numpy as np

class LocalInfluence:
    def __init__(self, weighted_csv, community_csv):
        self.weighted_csv = weighted_csv
        self.community_csv = community_csv

    def load(self):
        edges = pd.read_csv(self.weighted_csv)
        labels = pd.read_csv(self.community_csv)
        self.labels = labels
        self.G = nx.Graph()
        if "weight" not in edges.columns:
            edges["weight"] = 1.0
        for _, r in edges.iterrows():
            self.G.add_edge(int(r["source"]), int(r["target"]), weight=float(r["weight"]))

    def weighted_strength(self):
        ws = {}
        for n in self.G.nodes():
            ws[n] = sum(d["weight"] for _,_,d in self.G.edges(n, data=True))
        return ws

    def mixed_degree_decomposition(self):
        lam = 0.7
        comm = dict(zip(self.labels["node"], self.labels["community"]))
        mdd = {}
        for n in self.G.nodes():
            kin = 0
            kout = 0
            for nbr in self.G.neighbors(n):
                if comm[n] == comm[nbr]:
                    kin += 1
                else:
                    kout += 1
            mdd[n] = kin + lam*kout
        return mdd

    @staticmethod
    def normalize(d):
        vals = np.array(list(d.values()), dtype=float)
        mn, mx = vals.min(), vals.max()
        if mx == mn:
            return {k:1.0 for k in d}
        return {k:(v-mn)/(mx-mn) for k,v in d.items()}

    def compute(self):
        ws = self.weighted_strength()
        mdd = self.mixed_degree_decomposition()
        nws = self.normalize(ws)
        nmdd = self.normalize(mdd)
        rows=[]
        for n in self.G.nodes():
            c = self.labels.loc[self.labels.node==n,"community"].values[0]
            li = nws[n]*nmdd[n]
            rows.append([n,c,ws[n],mdd[n],nws[n],nmdd[n],li])
        return pd.DataFrame(rows, columns=[
            "node","community","weighted_strength","mdd",
            "norm_ws","norm_mdd","local_influence"
        ])

    def save(self, out="results/LI.csv"):
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        df = self.compute()
        df.to_csv(out,index=False)
        print(df.head())
        print("Saved:", out)

if __name__ == "__main__":
    model = LocalInfluence(
        "results/multilayer/weighted.csv",
        "results/community_labels.csv"
    )
    model.load()
    model.save()
