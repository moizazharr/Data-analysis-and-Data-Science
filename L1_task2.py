
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from google.colab import files

uploaded = files.upload()

df = pd.read_csv("1) iris.csv")

df.head()
num_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

summary=[]
for col in num_cols:
  modes = df[col].mode().tolist()
  summary.append({"Feature":col, "Mean":df[col].mean(), "Median":df[col].median(), "Mode": modes if len(modes) > 1 else modes[0],
                  "count":int(df[col].count()),"Std_Dev": round(df[col].std(), 4),  "Min": df[col].min(),  "Max": df[col].max()})

summary_df = pd.DataFrame(summary)
print(summary_df.to_string(index=False))

corr = df[num_cols].corr()
print(corr.round(4))

fig,axes=plt.subplots(2,2,figsize=(10,10))
fig.suptitle(
    "Iris Dataset — Feature Distributions (Histograms)",
    fontsize=14,
    fontweight="bold",
)
for ax,col in zip(axes.flat,num_cols):
  sns.histplot(data=df,x=col,hue="species",ax=ax)
  ax.set_title(f'Distribution of {col.replace("_", " ").title()}')
  ax.set_xlabel(f'{col.replace("_", " ").title()} (cm)')
  ax.set_ylabel("Frequency")
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("task2_histograms.png", dpi=150)
plt.show()

fig,axes=plt.subplots(2,2,figsize=(10,10))
fig.suptitle("Iris Dataset — Feature Spread & Outliers by Species (Boxplots)",
    fontsize=14,
    fontweight="bold")
for ax,col in zip(axes.flat,num_cols):
   sns.boxplot(
        data=df,
        x="species",
        y=col,
        hue="species",
        legend=False,
        ax=ax,
        palette="Set2",
    )
   ax.set_title(f'{col.replace("_", " ").title()} by Species')
   ax.set_xlabel("Species")
   ax.set_ylabel(f'{col.replace("_", " ").title()} (cm)')
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("task2_boxplots.png", dpi=150)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
fig.suptitle(
    "Iris Dataset — Feature Relationships & Correlation",
    fontsize=14,
    fontweight="bold",
)

sns.scatterplot(
    data=df,
    x="petal_length",
    y="petal_width",
    hue="species",
    style="species",
    s=70,
    ax=axes[0],
    palette="Set1",
)
axes[0].set_title("Petal Length vs. Petal Width by Species")
axes[0].set_xlabel("Petal Length (cm)")
axes[0].set_ylabel("Petal Width (cm)")
axes[0].legend(title="Species")

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1,
    square=True,
    ax=axes[1],
)
axes[1].set_title("Correlation Matrix (Numerical Features)")

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("task2_scatter_corr.png", dpi=150)
plt.show()

