
from pathlib import Path
import numpy as np
import pandas as pd

class EntropyWeighting:

    def __init__(self, li_csv, bc_csv, mp_csv):
        self.li_csv = li_csv
        self.bc_csv = bc_csv
        self.mp_csv = mp_csv

    def load(self):
        li = pd.read_csv(self.li_csv)[["node","local_influence"]]
        bc = pd.read_csv(self.bc_csv)[["node","bridge_connectivity"]]
        mp = pd.read_csv(self.mp_csv)[["node","multilayer_participation"]]
        self.df = li.merge(bc,on="node").merge(mp,on="node")

    @staticmethod
    def minmax(s):
        mn=s.min()
        mx=s.max()
        if mx==mn:
            return pd.Series(np.ones(len(s)), index=s.index)
        return (s-mn)/(mx-mn)

    def normalize(self):
        self.norm=self.df.copy()
        for c in ["local_influence","bridge_connectivity","multilayer_participation"]:
            self.norm[c]=self.minmax(self.norm[c])

    def compute(self):
        eps=1e-12
        n=len(self.norm)
        rows=[]
        dvals=[]
        cols=["local_influence","bridge_connectivity","multilayer_participation"]
        for c in cols:
            p=self.norm[c]+eps
            p=p/p.sum()
            e=-(p*np.log(p)).sum()/np.log(n)
            d=1-e
            rows.append([c,e,d])
            dvals.append(d)
        dvals=np.array(dvals)
        w=dvals/dvals.sum()
        for i in range(len(rows)):
            rows[i].append(w[i])
        self.weights=pd.DataFrame(rows,columns=["indicator","entropy","diversification","weight"])

    def save(self,out="results"):
        out=Path(out)
        out.mkdir(parents=True,exist_ok=True)
        self.df.to_csv(out/"merged_indicators.csv",index=False)
        self.norm.to_csv(out/"normalized_indicators.csv",index=False)
        self.weights.to_csv(out/"entropy_weights.csv",index=False)
        print(self.weights)

if __name__=="__main__":
    m=EntropyWeighting("results/LI.csv","results/BC.csv","results/MP.csv")
    m.load()
    m.normalize()
    m.compute()
    m.save()
