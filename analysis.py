"""
analysis.py
-----------
Minnesota weather data analysis.
Demonstrates: data loading, cleaning, exploratory analysis, and output.

Usage:
    python analysis.py
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import numpy as np

# ── Logging setup ──────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Constants ──────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent / "data"
INPUT_FILE = DATA_DIR / "4299748.csv"  
OUTPUT_FILE = DATA_DIR / "analysis_results.csv"


# ── Functions ──────────────────────────────────────────────────────────────────
def load_data(filepath: Path) -> pd.DataFrame:
    """Load the raw CSV file and return a DataFrame.

    Args:
        filepath: Path to the CSV file.

    Returns:
        Raw DataFrame with all original columns.

    Raises:
        FileNotFoundError: If the file doesn't exist.
        ValueError: If the file is empty.
    """
    log.info(f"Loading data from {filepath}")

    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        log.error(f"File not found: {filepath}")
        log.error("Make sure your CSV is in the data/ folder and the filename matches.")
        sys.exit(1)  # Exit with error code 1 (non-zero = something went wrong)

    if df.empty:
        raise ValueError(f"File is empty: {filepath}")

    log.info(f"Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize the raw DataFrame.

    Cleaning steps:
    1. Standardize column names to snake_case
    2. Parse date column to datetime
    3. Convert temperature from tenths of °C to °C 
    4. Convert precipitation from tenths of mm to mm (NOAA-specific)
    5. Handle missing values
    6. Remove duplicate rows"""

    log.info("Cleaning data...")
    original_rows = len(df)

    # Step 1: Standardize column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )
    log.info(f"Columns after rename: {list(df.columns)}")

    # Step 2: Parse the date column
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["year"] = df["date"].dt.year
        df["month"] = df["date"].dt.month
        df["month_name"] = df["date"].dt.strftime("%B")
        log.info("Parsed date column. Added year, month, month_name columns.")

    # Step 3 + 4: NOAA stores temps in tenths of degrees Celsius.
    for col in ["tmax", "tmin", "tavg"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce") / 10  
            df[f"{col}_f"] = df[col] * 9/5 + 32  

    if "prcp" in df.columns:
        df["prcp"] = pd.to_numeric(df["prcp"], errors="coerce") / 10 

    if "snow" in df.columns:
        df["snow"] = pd.to_numeric(df["snow"], errors="coerce") / 10

    # Step 5: Handle missing values — log how many we have before and after
    missing_before = df.isnull().sum().sum()
    df = df.dropna(subset=["date"])
    missing_after = df.isnull().sum().sum()
    log.info(f"Missing values: {missing_before:,} → {missing_after:,} "
             f"(dropped {missing_before - missing_after:,})")

    # Step 6: Remove duplicate rows
    dupes = df.duplicated().sum()
    df = df.drop_duplicates()
    if dupes > 0:
        log.info(f"Removed {dupes:,} duplicate rows")

    rows_removed = original_rows - len(df)
    log.info(f"Cleaning complete. {len(df):,} rows remain "
             f"({rows_removed:,} rows removed from original {original_rows:,})")
    return df


def analyze_data(df: pd.DataFrame) -> pd.DataFrame:
    """Answer 5 analytical questions about the dataset. """

    log.info("Running analysis...")
    results = [] 

    # ── Question 1: What is the average max temperature by month? ──────────────
    # Uses: groupby, mean, round
    # Answers: which months are hottest/coldest on average
    log.info("Q1: Average max temperature by month")
    if "tmax_f" in df.columns and "month_name" in df.columns:
        q1 = (
            df.groupby(["month", "month_name"])["tmax_f"]
            .mean()
            .round(1)
            .reset_index()
            .sort_values("month")
            .rename(columns={"tmax_f": "avg_max_temp_f"})
        )
        q1["question"] = "Q1: Avg max temp by month"
        q1["value"] = q1["avg_max_temp_f"].astype(str) + "°F"
        q1["category"] = q1["month_name"]
        results.append(q1[["question", "category", "value"]])
        log.info(f"  Hottest month: {q1.loc[q1['avg_max_temp_f'].idxmax(), 'month_name']} "
                 f"({q1['avg_max_temp_f'].max():.1f}°F)")
        log.info(f"  Coldest month: {q1.loc[q1['avg_max_temp_f'].idxmin(), 'month_name']} "
                 f"({q1['avg_max_temp_f'].min():.1f}°F)")

    # ── Question 2: What is the total annual snowfall by year? ─────────────────
    # Uses: groupby, sum, sort_values
    # Answers: was last year snowier than average?
    log.info("Q2: Total annual snowfall by year")
    if "snow" in df.columns and "year" in df.columns:
        q2 = (
            df.groupby("year")["snow"]
            .sum()
            .round(1)
            .reset_index()
            .rename(columns={"snow": "total_snowfall_mm"})
        )
        q2["question"] = "Q2: Annual snowfall"
        q2["category"] = q2["year"].astype(str)
        q2["value"] = q2["total_snowfall_mm"].astype(str) + " mm"
        results.append(q2[["question", "category", "value"]])
        log.info(f"  Snowiest year: {q2.loc[q2['total_snowfall_mm'].idxmax(), 'year']} "
                 f"({q2['total_snowfall_mm'].max():.1f} mm)")
        log.info(f"  Least snowy year: {q2.loc[q2['total_snowfall_mm'].idxmin(), 'year']} "
                 f"({q2['total_snowfall_mm'].min():.1f} mm)")

    # ── Question 3: How many days per year exceeded 90°F? ─────────────────────
    # Uses: boolean filtering, groupby, count
    # Answers: is MN getting more extreme heat days over time?
    log.info("Q3: Days per year above 90°F")
    #if "tmax_f" in df.columns and "year" in df.columns:
    hot_days = df[df["tmax_f"] >= 90]
    if hot_days.empty:
        log.info("  No days above 90°F found in dataset — skipping Q3")
    else:  
        q3 = (
            hot_days.groupby("year")
            .size()  
            .reset_index(name="days_above_90f")
        )
        q3["question"] = "Q3: Days above 90°F per year"
        q3["category"] = q3["year"].astype(str)
        q3["value"] = q3["days_above_90f"].astype(str) + " days"
        results.append(q3[["question", "category", "value"]])
        log.info(f"  Most extreme heat days: {q3.loc[q3['days_above_90f'].idxmax(), 'year']} "
                 f"({q3['days_above_90f'].max()} days)")

    # ── Question 4: What is the temperature range (max - min) trend by year? ───
    # Uses: groupby with multiple aggregations, computed columns
    # Answers: are daily temperature swings changing over time?
    log.info("Q4: Average daily temperature range by year")
    if "tmax_f" in df.columns and "tmin_f" in df.columns and "year" in df.columns:
        df["temp_range_f"] = df["tmax_f"] - df["tmin_f"]
        q4 = (
            df.groupby("year")["temp_range_f"]
            .mean()
            .round(1)
            .reset_index()
            .rename(columns={"temp_range_f": "avg_daily_temp_range_f"})
        )
        q4["question"] = "Q4: Avg daily temp range by year"
        q4["category"] = q4["year"].astype(str)
        q4["value"] = q4["avg_daily_temp_range_f"].astype(str) + "°F"
        results.append(q4[["question", "category", "value"]])

    # ── Question 5: Which month has the most precipitation on average? ─────────
    # Uses: groupby, mean, sort_values, idxmax
    # Answers: when should you carry an umbrella in MN?
    log.info("Q5: Average monthly precipitation")
    if "prcp" in df.columns and "month_name" in df.columns:
        q5 = (
            df.groupby(["month", "month_name"])["prcp"]
            .mean()
            .round(2)
            .reset_index()
            .sort_values("month")
            .rename(columns={"prcp": "avg_daily_precip_mm"})
        )
        q5["question"] = "Q5: Avg daily precipitation by month"
        q5["category"] = q5["month_name"]
        q5["value"] = q5["avg_daily_precip_mm"].astype(str) + " mm"
        results.append(q5[["question", "category", "value"]])
        log.info(f"  Wettest month: {q5.loc[q5['avg_daily_precip_mm'].idxmax(), 'month_name']} "
                 f"({q5['avg_daily_precip_mm'].max():.2f} mm/day avg)")

    # Combine all results into one DataFrame
    if results:
        combined = pd.concat(results, ignore_index=True)
        log.info(f"Analysis complete. {len(combined):,} result rows across 5 questions.")
        return combined
    else:
        log.warning("No results generated. Check that your column names match the script.")
        return pd.DataFrame()


def save_results(results: pd.DataFrame, output_path: Path) -> None:
    """Save analysis results to a CSV file."""
    log.info(f"Saving results to {output_path}")
    results.to_csv(output_path, index=False)
    log.info(f"Saved {len(results):,} rows to {output_path.name}")


# ── Main ────────────────────────────────────────────────────────────
def main() -> None:
    """Run the full analysis pipeline."""
    log.info("=== Starting analysis pipeline ===")

    df_raw = load_data(INPUT_FILE)
    df_clean = clean_data(df_raw)
    results = analyze_data(df_clean)

    if not results.empty:
        save_results(results, OUTPUT_FILE)
        log.info("=== Pipeline complete ===")
        log.info(f"Results saved to: {OUTPUT_FILE}")
    else:
        log.error("No results to save. Check the warnings above.")
        sys.exit(1)


if __name__ == "__main__":
    main()