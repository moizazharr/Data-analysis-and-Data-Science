

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from google.colab import files

# Load dataset
uploaded = files.upload()
df = pd.read_csv("1) iris.csv")
num_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

# 1. Bar plot: Average measurement by species
mean_by_species = df.groupby("species")[num_cols].mean().reset_index()
mean_melted = mean_by_species.melt(
    id_vars="species", var_name="Feature", value_name="Mean_CM"
)
mean_melted["Feature"] = (
    mean_melted["Feature"].str.replace("_", " ").str.title()
)

plt.figure(figsize=(10, 6))
ax = sns.barplot(
    data=mean_melted, x="Feature", y="Mean_CM", hue="species", palette="viridis"
)
plt.title("Average Measurement (cm) by Iris Species", fontsize=13, fontweight="bold")
plt.xlabel("Morphological Feature")
plt.ylabel("Mean Length / Width (cm)")
plt.legend(title="Species")
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8.5)
plt.tight_layout()
plt.savefig("task3_bar_plot.png", dpi=150)
plt.show()

# 2. Line chart: Sepal length vs. Petal length across samples
plt.figure(figsize=(11, 5.5))
plt.plot(
    df.index,
    df["sepal_length"],
    label="Sepal Length (cm)",
    color="#1f77b4",
    linewidth=1.8,
)
plt.plot(
    df.index,
    df["petal_length"],
    label="Petal Length (cm)",
    color="#ff7f0e",
    linewidth=1.8,
)
plt.axvline(49.5, color="gray", linestyle="--", alpha=0.7)
plt.axvline(99.5, color="gray", linestyle="--", alpha=0.7)
plt.text(24.5, 7.3, "Setosa", ha="center", fontweight="bold", color="#2ca02c")
plt.text(74.5, 7.3, "Versicolor", ha="center", fontweight="bold", color="#d62728")
plt.text(124.5, 7.3, "Virginica", ha="center", fontweight="bold", color="#9467bd")
plt.title(
    "Sepal Length vs. Petal Length Across Dataset Samples",
    fontsize=13,
    fontweight="bold",
)
plt.xlabel("Sample Index")
plt.ylabel("Measurement (cm)")
plt.ylim(0.5, 8.2)
plt.legend(loc="upper left", title="Measurement")
plt.tight_layout()
plt.savefig("task3_line_chart.png", dpi=150)
plt.show()

# 3. Scatter plot: Sepal length vs. Sepal width
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="sepal_length",
    y="sepal_width",
    hue="species",
    style="species",
    s=80,
    palette="Dark2",
)
plt.title(
    "Sepal Length vs. Sepal Width Across Iris Species",
    fontsize=13,
    fontweight="bold",
)
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Sepal Width (cm)")
plt.legend(title="Iris Species", frameon=True)
plt.tight_layout()
plt.savefig("task3_scatter_plot.png", dpi=150)
plt.show()

