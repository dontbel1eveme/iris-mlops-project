from sklearn.datasets import load_iris
import pandas as pd

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["target"] = iris.target

df["target_name"] = [
    iris.target_names[i] for i in iris.target
]

df.to_csv("data/iris.csv", index=False)

print("Dataset created: data/iris.csv")
print(f"Rows: {len(df)}")
print(f"Columns: {len(df.columns)}")
print(df.head())