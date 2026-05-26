import matplotlib.pyplot as plt
import pandas as pd
import os

df = pd.read_csv("vl2_fscdf.csv", header=None, names=["flow_size", "cdf"])

os.makedirs("figures", exist_ok=True)

fig, ax = plt.subplots(figsize=(9, 4))

ax.plot(df["flow_size"], df["cdf"], marker="o", markersize=4, linewidth=1.5, color="steelblue")

ax.set_xscale("log")
ax.set_xlim(left=1)
ax.set_xlabel("Flow Size (Bytes)", fontsize=12)
ax.set_ylabel("CDF", fontsize=12)
ax.set_title("Flow Size CDF", fontsize=13)
ax.set_ylim(0, 1.05)
ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)

plt.tight_layout()
plt.savefig("figures/vl2_cdf.png", dpi=150)
plt.show()
