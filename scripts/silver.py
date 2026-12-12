"""Add revenue, calendar, voucher, lead-time, and walk-in features."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "bronze_data.csv"
OUTPUT_PATH = ROOT / "data" / "silver_data.csv"


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing Bronze input: {INPUT_PATH}. Run scripts/bronze.py first.")
    df = pd.read_csv(INPUT_PATH, parse_dates=["Appointment_Date"])

    df["Gross_Revenue"] = df["Slots_Booked"] * df["Slot_Fee"]
    df["Net_Revenue"] = df["Gross_Revenue"] * (1 - df["Voucher_Discount"])
    df["Voucher_Amount"] = df["Gross_Revenue"] - df["Net_Revenue"]

    df["Appointment_Month"] = df["Appointment_Date"].dt.strftime("%Y-%m")
    df["Appointment_DayOfWeek"] = df["Appointment_Date"].dt.day_name()
    df["Is_Weekend"] = df["Appointment_Date"].dt.dayofweek.ge(5)

    discount = df["Voucher_Discount"]
    df["Voucher_Tier"] = np.select(
        [discount.eq(0), discount.le(0.10), discount.le(0.20)],
        ["Full Price", "Low", "Medium"],
        default="Deep",
    )

    lead = df["Lead_Time_Days"]
    df["Lead_Time_Bucket"] = np.select(
        [lead.eq(0), lead.between(1, 3), lead.between(4, 7)],
        ["Same-Day", "Short (1–3 days)", "Standard (4–7 days)"],
        default="Advance (>7 days)",
    )

    df["Is_Walk_In"] = df["Member_ID"].eq("WALK-IN")
    lost_statuses = df["Booking_Status"].astype(str).str.casefold().isin(["cancelled", "no-show"])
    df["Revenue_Lost"] = df["Gross_Revenue"].where(lost_statuses, 0.0)

    monetary_columns = ["Slot_Fee", "Gross_Revenue", "Net_Revenue", "Voucher_Amount", "Revenue_Lost"]
    df[monetary_columns] = df[monetary_columns].round(2)
    if df.isna().any().any():
        null_counts = df.isna().sum()
        raise AssertionError(f"Silver export still has null values:\n{null_counts[null_counts.gt(0)]}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, date_format="%Y-%m-%d")
    print(f"Enriched columns ({len(df.columns)}): {', '.join(df.columns)}")
    print(f"Silver dataset shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"Saved enriched dataset to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
