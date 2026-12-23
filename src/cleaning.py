"""Cleaning functions for the HDB resale flat price datasets."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

LEASE_YEARS = 99  # assumption: every HDB flat has a 99-year lease

def load_and_combine(raw_dir: Path) -> pd.DataFrame:
    """Load every CSV in raw_dir, tag each row with its source file, and concat them."""

    csv_files = sorted(Path(raw_dir).glob("*.csv"))

    combined = pd.concat((pd.read_csv(f, dtype={'block': str}).assign(source_file=f.stem) for f in csv_files), 
    ignore_index=True)
    combined["txn_id"] = np.arange(len(combined)) # for later question on graph

    return combined

def add_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the month column and record the approval/registration date basis."""
    df = df.copy()
    df["month"] = pd.to_datetime(df["month"], format="%Y-%m")
    df["year"] = df["month"].dt.year
    df["month_num"] = df["month"].dt.month
    df["date_basis"] = np.where(df["month"] < "2012-03-01", "approval", "registration")
    return df

def standardise_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Fix spelling and case differences in categorical columns."""
    df = df.copy()
    df["flat_type"] = df["flat_type"].str.upper().str.replace("MULTI GENERATION", "MULTI-GENERATION")
    df["flat_model"] = df["flat_model"].str.upper().str.strip()
    # TODO: strip whitespace on town and street_name too, if you saw any
    return df

def storey_midpoint(df: pd.DataFrame) -> pd.DataFrame:
    """Convert storey bands such as '01 TO 03' to their numeric midpoint."""
    df = df.copy()
    bounds = df["storey_range"].str.split(" TO ", expand=True).astype(int)
    df["storey_mid"] = bounds.mean(axis=1)
    return df

def parse_remaining_lease(value) -> float:
    """Turn '61 years 04 months', '61 years' or 61 into years as a float."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    years = re.search(r"(\d+)\s*year", value)
    months = re.search(r"(\d+)\s*month", value)
    return (int(years.group(1)) if years else 0) + (int(months.group(1)) / 12 if months else 0)

def derive_remaining_lease(df: pd.DataFrame, start_month: int = 7) -> pd.Series:
    """Estimate remaining lease from lease start year and sale date.

    start_month is the assumed month the lease began (7 = July, mid-year).
    """
    lease_end = df["lease_commence_date"] + LEASE_YEARS + (start_month - 1) / 12
    sale_time = df["year"] + (df["month_num"] - 1) / 12
    return lease_end - sale_time

def add_lease_features(df: pd.DataFrame, start_month: int = 7) -> pd.DataFrame:
    """Use published remaining lease where available, otherwise the derived estimate."""
    df = df.copy()
    published = df.get("remaining_lease", pd.Series(np.nan, index=df.index)).apply(parse_remaining_lease)
    derived = derive_remaining_lease(df, start_month)
    df["remaining_lease_published"] = published
    df["remaining_lease_years"] = published.fillna(derived)
    df["lease_source"] = np.where(published.notna(), "published", "derived")
    df["flat_age_at_sale"] = df["year"] - df["lease_commence_date"]
    return df

def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["price_per_sqm"] = df["resale_price"] / df["floor_area_sqm"]
    return df

def flag_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Flag known anomalous records (see notebook for the evidence)."""
    df = df.copy()
    df["anomaly_flag"] = False
    # Flag for the 24 resale anomalies found in 5 CHANGI VILLAGE RD, 3 ROOM, Resale price 177k and between 2009 Jan to May
    
    mask = ((df["block"] == "5")
    & (df["street_name"] == "CHANGI VILLAGE RD")
    & (df["flat_type"] == "3 ROOM")
    & (df["resale_price"] == 177000)
    & (df["month"].between("2009-01-01", "2009-05-31"))
    )
    df.loc[mask, "anomaly_flag"] = True

    return df

def clean_all(raw_dir: Path, start_month: int = 7) -> pd.DataFrame:
    """Run the full cleaning pipeline."""
    df = load_and_combine(raw_dir)
    df = add_dates(df)
    df = standardise_categories(df)
    df = storey_midpoint(df)
    df = add_lease_features(df, start_month)
    df = add_price_features(df)
    df = flag_anomalies(df)
    return df.drop(columns=["remaining_lease"])