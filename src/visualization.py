
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

class Visualization:

    def __init__(self,
                 gis_csv,
                 community_csv,
                 entropy_csv,
                 infection_csv,
                 sir_csv):

        self.gis_csv = gis_csv
        self.community_csv = community_csv
        self.entropy_csv = entropy_csv
        self.infection_csv = infection_csv
        self.sir_csv = sir_csv

    def load(self):
        self.gis = pd.read_csv(self.gis_csv)
        self.community = pd.read_csv(self.community_csv)
        self.entropy = pd.read_csv(self.entropy_csv)
        self.infection = pd.read_csv(self.infection_csv)
        self.sir = pd.read_csv(self.sir_csv)

    def top_gis(self, outdir):
        top = self.gis.nlargest(20, "GIS")
        plt.figure(figsize=(10,6))
        plt.bar(range(len(top)), top["GIS"])
        plt.xticks(range(len(top)), top["node"], rotation=90)
        plt.xlabel("Node")
        plt.ylabel("GIS")
        plt.title("Top 20 Influential Nodes")
        plt.tight_layout()
        plt.savefig(outdir/"gis_top20.png", dpi=300)
        plt.close()

    def community_sizes(self, outdir):
        plt.figure(figsize=(8,5))
        plt.bar(self.community["community"].astype(str),
                self.community["nodes"])
        plt.xlabel("Community")
        plt.ylabel("Nodes")
        plt.title("Community Size Distribution")
        plt.tight_layout()
        plt.savefig(outdir/"community_size.png", dpi=300)
        plt.close()

    def entropy_plot(self, outdir):
        plt.figure(figsize=(6,4))
        plt.bar(self.entropy["indicator"],
                self.entropy["weight"])
        plt.xlabel("Indicator")
        plt.ylabel("Entropy Weight")
        plt.title("Adaptive Entropy Weights")
        plt.tight_layout()
        plt.savefig(outdir/"entropy_weights.png", dpi=300)
        plt.close()

    def infection_curve(self, outdir):
        avg = self.infection.groupby("time")["infected"].mean()
        plt.figure(figsize=(8,5))
        plt.plot(avg.index, avg.values)
        plt.xlabel("Time Step")
        plt.ylabel("Average Infected")
        plt.title("Average Infection Curve")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(outdir/"infection_curve.png", dpi=300)
        plt.close()

    def spread_distribution(self, outdir):
        plt.figure(figsize=(7,5))
        plt.hist(self.sir["final_spread"], bins=20)
        plt.xlabel("Final Spread")
        plt.ylabel("Frequency")
        plt.title("Distribution of Final Spread Size")
        plt.tight_layout()
        plt.savefig(outdir/"spread_distribution.png", dpi=300)
        plt.close()

    def generate(self, output_dir="results/figures"):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.top_gis(out)
        self.community_sizes(out)
        self.entropy_plot(out)
        self.infection_curve(out)
        self.spread_distribution(out)
        print("Figures saved to", out)

if __name__ == "__main__":
    viz = Visualization(
        "results/GIS.csv",
        "results/community_summary.csv",
        "results/entropy_weights.csv",
        "results/infection_curve.csv",
        "results/sir_results.csv"
    )
    viz.load()
    viz.generate()
