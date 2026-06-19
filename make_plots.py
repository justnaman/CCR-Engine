"""
make_plots.py
--------------
Produces the visual outputs for the README / portfolio presentation:
  1. Exposure profile: EE, PFE(95%), with and without CSA
  2. CVA contribution by time bucket, for both counterparties
  3. Sample simulated rate paths (illustrates the Monte Carlo engine)
"""

import sys
sys.path.insert(0, "/home/claude/ccr-cva-project/src")

import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#222222",
    "text.color": "#222222",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "font.size": 11,
})

with open("/home/claude/ccr-cva-project/output/results.pkl", "rb") as f:
    data = pickle.load(f)

exposure = data["exposure"]
ee_with_csa = data["ee_with_csa"]
results = data["results"]
rate_paths_sample = data["rate_paths"]
time_grid = data["time_grid"]

millions = mticker.FuncFormatter(lambda x, p: f"${x/1e6:.1f}M")
thousands = mticker.FuncFormatter(lambda x, p: f"${x/1e3:.0f}K")

# ---------------------------------------------------------------
# Plot 1: Exposure profile
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5.5))
t = exposure["eval_times"]
ax.plot(t, exposure["EE"], color="#1f5fa8", linewidth=2.2, label="EE (no CSA)")
ax.plot(t, exposure["PFE"], color="#c0392b", linewidth=2.2, label="PFE 95% (no CSA)")
ax.plot(t, ee_with_csa, color="#1f5fa8", linewidth=2.0, linestyle="--",
        label=f"EE (with ${data['csa_threshold']/1e6:.0f}M CSA threshold)")
ax.fill_between(t, 0, exposure["EE"], color="#1f5fa8", alpha=0.08)

ax.set_xlabel("Time (years)")
ax.set_ylabel("Exposure (USD)")
ax.set_title("Counterparty Exposure Profile — 5Y USD Fixed-for-Floating IRS\n$50mm Notional, Bank Pays Fixed @ 4.50%",
              fontsize=12, fontweight="bold", pad=14)
ax.yaxis.set_major_formatter(thousands)
ax.legend(frameon=False, loc="upper right")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("/home/claude/ccr-cva-project/output/01_exposure_profile.png", dpi=160)
plt.close()
print("Saved 01_exposure_profile.png")

# ---------------------------------------------------------------
# Plot 2: CVA contribution by time bucket, both counterparties
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5.5))
names = list(results.keys())
short_names = ["Counterparty A (A-rated)", "Counterparty B (BB-rated)"]
colors = ["#1f5fa8", "#c0392b"]

bar_width = (t[1] - t[0]) * 0.42
for i, name in enumerate(names):
    contrib = results[name]["cva_contributions"]
    offset = (i - 0.5) * bar_width
    ax.bar(t + offset, contrib, width=bar_width,
           label=f"{short_names[i]} — total CVA ${results[name]['total_cva']:,.0f}",
           color=colors[i], alpha=0.9, edgecolor="white", linewidth=0.3)

ax.set_xlabel("Time (years)")
ax.set_ylabel("CVA Contribution (USD)")
ax.set_title("CVA Contribution by Time Bucket — Credit Quality Comparison",
             fontsize=12, fontweight="bold", pad=14)
ax.legend(frameon=False, loc="upper right", fontsize=9.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("/home/claude/ccr-cva-project/output/02_cva_comparison.png", dpi=160)
plt.close()
print("Saved 02_cva_comparison.png")

# ---------------------------------------------------------------
# Plot 3: Sample simulated rate paths
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5))
for i in range(rate_paths_sample.shape[0]):
    ax.plot(time_grid, rate_paths_sample[i], color="#1f5fa8", alpha=0.06, linewidth=0.8)
mean_path = rate_paths_sample.mean(axis=0)
ax.plot(time_grid, mean_path, color="#c0392b", linewidth=2.2, label="Mean path")
ax.set_xlabel("Time (years)")
ax.set_ylabel("Short rate")
ax.set_title("Simulated Short-Rate Paths — Hull-White One-Factor Model (200 of 20,000 shown)",
             fontsize=12, fontweight="bold", pad=14)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
ax.legend(frameon=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("/home/claude/ccr-cva-project/output/03_rate_paths.png", dpi=160)
plt.close()
print("Saved 03_rate_paths.png")

print("\nAll plots saved to output/")
