from src.data.loader import load_raw_data
from src.data.validation import validate_data


def main():
    df = load_raw_data()
    report = validate_data(df)

    print("\nDATASET OVERVIEW")
    print("----------------")
    print(f"Rows: {report['rows']}")
    print(f"Columns: {report['columns']}")

    print("\nDUPLICATES")
    print("----------")
    print(f"Duplicate rows: {report['duplicate_rows']}")
    print(
        "Duplicate customer IDs: "
        f"{report['duplicate_customer_ids']}"
    )

    print("\nMISSING VALUES")
    print("--------------")

    missing = report["missing_values"]
    missing = missing[missing > 0]

    if missing.empty:
        print("No missing values found.")
    else:
        print(missing)

    print("\nCHURN DISTRIBUTION")
    print("------------------")
    print(report["churn_values"])

    print("\nINVALID CHURN VALUES")
    print("--------------------")
    print(report["invalid_churn_values"])


if __name__ == "__main__":
    main()
