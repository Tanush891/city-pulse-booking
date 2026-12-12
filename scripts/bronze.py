"""Clean raw City Pulse Booking exports into a complete Bronze dataset."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw_data.csv"
OUTPUT_PATH = ROOT / "data" / "bronze_data.csv"

REQUIRED_COLUMNS = [
    "Booking_ID", "Appointment_Date", "Center_City", "Center_Zone", "Member_ID",
    "Membership_Tier", "Service_Category", "Package_Code", "Slots_Booked",
    "Slot_Fee", "Voucher_Discount", "Payment_Mode", "Booking_Status",
    "Experience_Rating", "Lead_Time_Days",
]

CITY_MAP = {
    "mumbai": "Mumbai", "mumabi": "Mumbai",
    "pune": "Pune",
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "delhi": "Delhi", "new delhi": "Delhi",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
}
ZONE_BY_CITY = {
    "Mumbai": "West", "Pune": "West", "Bengaluru": "South",
    "Hyderabad": "South", "Delhi": "North",
}


def audit(label: str, before: int, frame: pd.DataFrame) -> None:
    print(f"{label:<42} {before:>6,} -> {len(frame):>6,} rows ({before - len(frame):,} removed)")


def normalize_voucher(value: object) -> float:
    if pd.isna(value):
        return 0.0
    raw = str(value).strip().replace(",", "")
    is_percent = raw.endswith("%")
    if is_percent:
        raw = raw[:-1].strip()
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if is_percent:
        number /= 100.0
    elif number >= 1 and number.is_integer():
        # Integer exports such as 10 mean 10%, while decimal values such as .10
        # are already proportions.
        number /= 100.0
    return number if 0.0 <= number <= 0.50 else 0.0


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Missing input file: {RAW_PATH}\n"
            "Place the supplied raw_data.csv in the project's data/ folder."
        )

    df = pd.read_csv(RAW_PATH, dtype=str)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"raw_data.csv is missing required columns: {', '.join(missing_columns)}")

    initial_count = len(df)
    print(f"Bronze cleaning audit — source rows: {initial_count:,}")

    before = len(df)
    df = df.drop_duplicates().copy()
    audit("Exact duplicate rows", before, df)

    # Strip whitespace consistently before any field-specific normalization.
    for column in df.select_dtypes(include=["object", "string"]).columns:
        df[column] = df[column].map(lambda value: value.strip() if isinstance(value, str) else value)

    for column in ["Service_Category", "Membership_Tier", "Booking_Status"]:
        df[column] = df[column].map(lambda value: value.title() if isinstance(value, str) else value)

    city_key = df["Center_City"].fillna("").astype(str).str.strip().str.casefold()
    df["Center_City"] = city_key.map(CITY_MAP).fillna(df["Center_City"].fillna("Unknown").astype(str).str.strip().str.title())

    payment_key = df["Payment_Mode"].fillna("").astype(str).str.strip().str.casefold()
    payment_map = {
        "cc": "Credit Card", "credit card": "Credit Card",
        "dc": "Debit Card", "debit card": "Debit Card",
        "wallet": "Digital Wallet", "digital wallet": "Digital Wallet",
        "venue": "Pay at Venue", "pay at venue": "Pay at Venue",
        "upi": "UPI", "": "Unknown", "nan": "Unknown",
    }
    df["Payment_Mode"] = payment_key.map(payment_map).fillna(payment_key.str.title())

    before = len(df)
    df["Appointment_Date"] = pd.to_datetime(
        df["Appointment_Date"], format="mixed", dayfirst=True, errors="coerce"
    )
    df = df.dropna(subset=["Appointment_Date"]).copy()
    audit("Invalid or missing appointment dates", before, df)

    slot_text = df["Slots_Booked"].fillna("").astype(str).str.strip().str.casefold()
    slot_text = slot_text.replace({"two": "2", "three": "3"})
    df["Slots_Booked"] = pd.to_numeric(slot_text, errors="coerce")

    fee_text = df["Slot_Fee"].fillna("").astype(str).str.replace(r"[$,\s]", "", regex=True)
    df["Slot_Fee"] = pd.to_numeric(fee_text, errors="coerce")

    lead_text = (df["Lead_Time_Days"].fillna("").astype(str).str.strip()
                 .str.replace(r"\s*days?$", "", case=False, regex=True))
    df["Lead_Time_Days"] = pd.to_numeric(lead_text, errors="coerce")

    df["Voucher_Discount"] = df["Voucher_Discount"].map(normalize_voucher).astype(float)
    df["Experience_Rating"] = pd.to_numeric(df["Experience_Rating"], errors="coerce")

    # Invalid first copies are removed before Booking_ID deduplication, allowing
    # a later usable copy of the same booking to survive.
    before = len(df)
    df = df[df["Slots_Booked"].notna() & df["Slots_Booked"].gt(0) & df["Slots_Booked"].le(20)].copy()
    audit("Missing, non-positive, or >20 slots", before, df)

    before = len(df)
    df = df.drop_duplicates(subset=["Booking_ID"], keep="first").copy()
    audit("Duplicate Booking_ID values", before, df)
    df["Slots_Booked"] = df["Slots_Booked"].astype(int)

    # Normalize zone spelling and fill missing zones from the canonical city.
    zone_key = df["Center_Zone"].fillna("").astype(str).str.strip().str.casefold()
    zone_names = {"west": "West", "south": "South", "north": "North"}
    df["Center_Zone"] = zone_key.map(zone_names)
    missing_zone = df["Center_Zone"].isna()
    df.loc[missing_zone, "Center_Zone"] = df.loc[missing_zone, "Center_City"].map(ZONE_BY_CITY)
    df["Center_Zone"] = df["Center_Zone"].fillna("Unknown")

    df["Member_ID"] = df["Member_ID"].replace(r"^\s*$", np.nan, regex=True).fillna("WALK-IN")
    df["Membership_Tier"] = df["Membership_Tier"].replace(r"^\s*$", np.nan, regex=True).fillna("Standard")

    df["Slot_Fee"] = df["Slot_Fee"].where(df["Slot_Fee"] > 0)
    package_medians = df.groupby("Package_Code", dropna=False)["Slot_Fee"].transform("median")
    global_fee_median = df["Slot_Fee"].median()
    if pd.isna(global_fee_median):
        raise ValueError("No positive Slot_Fee values remain, so missing fees cannot be imputed.")
    df["Slot_Fee"] = df["Slot_Fee"].fillna(package_medians).fillna(global_fee_median)

    df["Lead_Time_Days"] = df["Lead_Time_Days"].where(df["Lead_Time_Days"] >= 0)
    lead_median = df["Lead_Time_Days"].median()
    df["Lead_Time_Days"] = df["Lead_Time_Days"].fillna(lead_median if pd.notna(lead_median) else 0).round().astype(int)

    df["Experience_Rating"] = df["Experience_Rating"].where(df["Experience_Rating"].between(1.0, 5.0))
    category_medians = df.groupby("Service_Category")["Experience_Rating"].transform("median")
    rating_median = df["Experience_Rating"].median()
    fallback_rating = rating_median if pd.notna(rating_median) else 5.0
    df["Experience_Rating"] = df["Experience_Rating"].fillna(category_medians).fillna(fallback_rating).round(1)

    # Handle any remaining blanks in categorical source fields while preserving
    # the explicitly specified walk-in and Standard defaults.
    text_defaults = {
        "Booking_ID": "UNKNOWN-BOOKING", "Center_City": "Unknown", "Center_Zone": "Unknown",
        "Member_ID": "WALK-IN", "Membership_Tier": "Standard", "Service_Category": "Unknown",
        "Package_Code": "Unknown", "Payment_Mode": "Unknown", "Booking_Status": "Unknown",
    }
    for column, default in text_defaults.items():
        df[column] = df[column].replace(r"^\s*$", np.nan, regex=True).fillna(default)
    missing_booking_id = df["Booking_ID"].eq("UNKNOWN-BOOKING")
    df.loc[missing_booking_id, "Booking_ID"] = [f"UNKNOWN-BOOKING-{i}" for i in df.index[missing_booking_id]]

    df = df.reset_index(drop=True)
    if df.isna().any().any():
        null_counts = df.isna().sum()
        raise AssertionError(f"Bronze export still has null values:\n{null_counts[null_counts.gt(0)]}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, date_format="%Y-%m-%d")
    print(f"Final row count: {len(df):,} (removed {initial_count - len(df):,})")
    print(f"Saved cleaned dataset to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
