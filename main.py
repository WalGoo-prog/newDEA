import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
sample_submission = pd.read_csv("data/sample_submission.csv")


if __name__ == '__main__':
    train_only_cols = list(set(train.columns) - set(test.columns))
    print("train에만 있는 컬럼:", train_only_cols)

    missing_table = pd.DataFrame({
        "missing_count": train.isnull().sum(),
        "missing_ratio": train.isnull().mean()
    }).sort_values("missing_ratio", ascending=False)

    top_missing = missing_table[missing_table["missing_count"] > 0].head(30)

    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=top_missing.reset_index(),
        x="index",
        y="missing_ratio"
    )
    plt.xticks(rotation=90)
    plt.title("Top 30 Missing Value Ratios")
    plt.xlabel("Feature")
    plt.ylabel("Missing Ratio")
    plt.show()
