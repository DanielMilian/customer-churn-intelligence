import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.config import PROCESSED_DATA_DIR, ROOT_DIR


def main():
    data_path = (
        PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"
    )

    output_dir = ROOT_DIR / "reports" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    # 1. Overall churn distribution
    churn_counts = df["Churn"].value_counts().reindex(
        ["No", "Yes"]
    )

    churn_rate = (df["Churn"] == "Yes").mean() * 100

    print("\nCHURN OVERVIEW")
    print("--------------")
    print(churn_counts)
    print(f"\nChurn rate: {churn_rate:.2f}%")

    print("\nNUMERIC SUMMARY")
    print("---------------")
    print(
        df[
            ["tenure", "MonthlyCharges", "TotalCharges"]
        ].describe().round(2)
    )

    # Plot churn distribution.
    ax = churn_counts.plot(
        kind="bar",
        figsize=(7, 5),
        rot=0,
        title="Customer Churn Distribution",
    )

    ax.set_xlabel("Churn")
    ax.set_ylabel("Number of Customers")

    plt.tight_layout()
    plt.savefig(
        output_dir / "churn_distribution.png",
        dpi=150,
    )
    plt.close()

    # 2. Churn rate by contract type.
    contract_churn = (
        df.groupby("Contract")["Churn"]
        .apply(lambda values: (values == "Yes").mean())
        .sort_values(ascending=False)
        * 100
    )

    print("\nCHURN RATE BY CONTRACT")
    print("----------------------")
    print(contract_churn.round(2))

    ax = contract_churn.plot(
        kind="bar",
        figsize=(8, 5),
        rot=0,
        title="Churn Rate by Contract Type",
    )

    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Churn Rate (%)")

    plt.tight_layout()
    plt.savefig(
        output_dir / "churn_by_contract.png",
        dpi=150,
    )
    plt.close()

    # 3. Tenure distribution by churn status.
    fig, ax = plt.subplots(figsize=(8, 5))

    for status in ["No", "Yes"]:
        df.loc[df["Churn"] == status, "tenure"].plot(
            kind="hist",
            bins=30,
            alpha=0.5,
            label=status,
            ax=ax,
        )

    ax.set_title("Customer Tenure by Churn Status")
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Number of Customers")
    ax.legend(title="Churn")

    plt.tight_layout()
    plt.savefig(
        output_dir / "tenure_by_churn.png",
        dpi=150,
    )
    plt.close()

    print("\nCharts saved to:")
    print(output_dir)


if __name__ == "__main__":
    main()
