from src.config import PROCESSED_DATA_DIR
from src.data.loader import load_raw_data
from src.preprocessing.cleaning import clean_data


def main():
    print("Loading raw dataset...")
    df = load_raw_data()

    print(f"Raw shape: {df.shape}")

    print("\nCleaning dataset...")
    cleaned_df = clean_data(df)

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"
    )

    cleaned_df.to_csv(output_path, index=False)

    print("\nCleaning complete!")
    print(f"Cleaned shape: {cleaned_df.shape}")
    print(f"Saved to: {output_path}")

    print("\nData types:")
    print(cleaned_df.dtypes)

    print("\nRemaining missing values:")
    print(cleaned_df.isna().sum().sum())


if __name__ == "__main__":
    main()
