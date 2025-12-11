# visualize_results.py
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
sns.set(style="whitegrid")

# --- Example data (replace with your real measurements) ---
# Single example point from screenshot
example = {"fidelity": 0.93, "conciseness": 0.47, "latencies": {
    "preprocessing": 0.8, "per_chunk_inference": 12.5, "final_inference": 4.0, "quality_check": 1.1, "tts": 6.0
}}

# Synthetic dataset for distributions (replace with real run metrics)
np.random.seed(1)
fidelities = np.clip(np.random.normal(0.75, 0.12, 100), 0, 1)
compressions = np.clip(np.random.normal(0.30, 0.12, 100), 0.05, 0.9)
doc_types = np.random.choice(["News", "Technical", "Narrative"], size=100, p=[0.4,0.3,0.3])
# Build DataFrame
df = pd.DataFrame({"fidelity": fidelities, "compression": compressions, "doc_type": doc_types})

# --- Plot 1: Fidelity vs Conciseness scatter ---
plt.figure(figsize=(6,4))
plt.scatter(df["compression"], df["fidelity"], alpha=0.6, label="samples", s=50)
plt.scatter([example["conciseness"]], [example["fidelity"]], color="red", s=120, label="Example (screenshot)")
plt.axvspan(0.15, 0.40, color='green', alpha=0.06, label="Optimal compression (0.15-0.40)")
plt.xlabel("Compression Ratio (summary / original)")
plt.ylabel("Semantic Similarity (fidelity)")
plt.title("Fidelity vs Compression")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("fidelity_vs_compression.png", dpi=150)
plt.close()

# --- Plot 2: Component Latency Breakdown (stacked bar) ---
lat = example["latencies"]
components = list(lat.keys())
values = list(lat.values())
plt.figure(figsize=(8,2.6))
plt.barh(["Sample Run"], values, color=sns.color_palette("muted", len(values)))
# place labels
xpos = np.cumsum(values) - np.array(values)/2
for x, comp in zip(xpos, components):
    plt.text(x, 0, comp, va='center', ha='center', color='white', fontsize=9)
plt.title("Latency Breakdown (seconds) — Example Run")
plt.xlabel("Seconds")
plt.xlim(0, sum(values)*1.1)
plt.tight_layout()
plt.savefig("latency_breakdown.png", dpi=150)
plt.close()

# --- Plot 3: Semantic Similarity Distribution (histogram) ---
plt.figure(figsize=(6,3))
sns.histplot(df["fidelity"], bins=12, kde=True, color="skyblue")
plt.axvline(0.5, color='red', linestyle='--', label="Fair threshold (0.50)")
plt.axvline(0.65, color='orange', linestyle='--', label="Good threshold (0.65)")
plt.axvline(0.82, color='green', linestyle='--', label="Excellent threshold (0.82)")
plt.title("Semantic Similarity Distribution")
plt.xlabel("Similarity")
plt.legend()
plt.tight_layout()
plt.savefig("similarity_histogram.png", dpi=150)
plt.close()

# --- Plot 4: Compression Ratio by Document Type (boxplot) ---
plt.figure(figsize=(6,3))
sns.boxplot(x="doc_type", y="compression", data=df, palette="pastel")
plt.title("Compression Ratio by Document Type")
plt.ylabel("Compression Ratio (summary / original)")
plt.xlabel("")
plt.tight_layout()
plt.savefig("compression_by_type.png", dpi=150)
plt.close()

print("Saved: fidelity_vs_compression.png, latency_breakdown.png, similarity_histogram.png, compression_by_type.png")