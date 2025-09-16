import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load dataset
file_path = "BMW sales data (2010-2024) (1).csv"
df = pd.read_csv(file_path)

# Set Seaborn style
sns.set(style="whitegrid")

# 1. Sales volume trend over years
plt.figure(figsize=(12,6))
sns.lineplot(data=df, x="Year", y="Sales_Volume", estimator=np.sum, ci=None, marker="o")
plt.title("BMW Sales Volume Trend (2010-2024)", fontsize=14)
plt.ylabel("Total Sales Volume")
plt.xlabel("Year")
plt.show()

# 2. Sales volume by region
plt.figure(figsize=(12,6))
sns.barplot(data=df, x="Region", y="Sales_Volume", estimator=np.sum, ci=None, palette="viridis")
plt.title("BMW Sales Volume by Region", fontsize=14)
plt.ylabel("Total Sales Volume")
plt.xlabel("Region")
plt.xticks(rotation=45)
plt.show()

# 3. Price distribution by fuel type
plt.figure(figsize=(10,6))
sns.boxplot(data=df, x="Fuel_Type", y="Price_USD", palette="Set2")
plt.title("BMW Price Distribution by Fuel Type", fontsize=14)
plt.ylabel("Price (USD)")
plt.xlabel("Fuel Type")
plt.show()

# 4. Correlation heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap of Numeric Features", fontsize=14)
plt.show()

# 5. Top 10 models by sales volume
top_models = df.groupby("Model")["Sales_Volume"].sum().sort_values(ascending=False).head(10)
plt.figure(figsize=(12,6))
sns.barplot(x=top_models.index, y=top_models.values, palette="mako")
plt.title("Top 10 BMW Models by Sales Volume", fontsize=14)
plt.ylabel("Total Sales Volume")
plt.xlabel("Model")
plt.xticks(rotation=45)
plt.show()
