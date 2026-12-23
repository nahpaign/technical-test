"""Cleaning functions for the HDB resale flat price datasets."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

LEASE_YEARS = 99           # assumption: every HDB flat has a 99-year lease
PRECISE_LEASE_FROM = 2017  # published remaining lease is month-precise from 2017


# ---------- Loading ----------
def load_and_combine(raw_dir: Path) -> pd.DataFrame:
    """Load every CSV in raw_dir, tag each row with its source file, and concat them."""
    csv_files = sorted(Path(raw_dir).glob("*.csv"))
    combined = pd.concat(
        (pd.read_csv(f, dtype={"block": str}).assign(source_file=f.stem) for f in csv_files),
        ignore_index=True,
    )
    combined["txn_id"] = np.arange(len(combined))  # unique ID, also used as graph node ID
    return combined


# ---------- Dates and categories ----------
def add_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the month column and record the approval/registration date basis."""
    df = df.copy()
    df["month"] = pd.to_datetime(df["month"], format="%Y-%m")
    df["year"] = df["month"].dt.year
    df["month_num"] = df["month"].dt.month
    df["date_basis"] = np.where(df["month"] < "2012-03-01", "approval", "registration")
    return df


def standardise_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Fix spelling, case and whitespace differences in categorical columns."""
    df = df.copy()
    for col in ["town", "street_name", "block", "flat_type", "flat_model", "storey_range"]:
        df[col] = df[col].str.strip().str.upper()
    df["flat_type"] = df["flat_type"].str.replace("MULTI GENERATION", "MULTI-GENERATION")
    return df


def add_address(df: pd.DataFrame) -> pd.DataFrame:
    """Combine block and street into one address key (one block = one address)."""
    df = df.copy()
    df["address"] = df["block"] + " " + df["street_name"]
    return df


def storey_midpoint(df: pd.DataFrame) -> pd.DataFrame:
    """Convert storey bands such as '01 TO 03' to their numeric midpoint."""
    df = df.copy()
    bounds = df["storey_range"].str.split(" TO ", expand=True).astype(int)
    df["storey_mid"] = bounds.mean(axis=1)
    return df


# ---------- Remaining lease ----------
def parse_remaining_lease(value) -> float:
    """Turn '61 years 04 months', '61 years' or 61 into years as a float."""
    if pd.isna(value):
        return np.nan
    if not isinstance(value, str):  # numbers (incl. numpy ints) from the 2015-16 file
        return float(value)
    years = re.search(r"(\d+)\s*year", value)
    months = re.search(r"(\d+)\s*month", value)
    return (int(years.group(1)) if years else 0) + (int(months.group(1)) / 12 if months else 0)


def derive_remaining_lease(df: pd.DataFrame, start_month=5) -> pd.Series:
    """Remaining lease from lease start year, assumed start month and sale date.

    start_month can be one month for all rows (e.g. 5) or one month per row.
    """
    lease_end = df["lease_commence_date"] + LEASE_YEARS + (np.asarray(start_month) - 1) / 12
    sale_time = df["year"] + (df["month_num"] - 1) / 12
    return lease_end - sale_time


def implied_start_month(df: pd.DataFrame) -> pd.Series:
    """Rearrange the lease formula to find the start month implied by a published value."""
    sale_time = df["year"] + (df["month_num"] - 1) / 12
    m = 1 + 12 * (df["remaining_lease_published"] + sale_time
                  - df["lease_commence_date"] - LEASE_YEARS)
    return m.round().clip(1, 12).astype(int)


def estimate_block_months(df: pd.DataFrame, first_year: int = PRECISE_LEASE_FROM,
                          last_year: int | None = None) -> pd.Series:
    """Most common implied lease start month per block, from month-precise records."""
    sel = df["remaining_lease_published"].notna() & (df["year"] >= first_year)
    if last_year is not None:
        sel &= df["year"] <= last_year
    precise = df[sel]
    months = implied_start_month(precise)
    return (months.groupby([precise["address"], precise["lease_commence_date"]])
                  .agg(lambda s: s.mode().iloc[0])
                  .rename("lease_start_month"))


def lookup_block_months(df: pd.DataFrame, block_month: pd.Series) -> pd.Series:
    """Each row's block start month (NaN if the block isn't in the table)."""
    keys = df[["address", "lease_commence_date"]]
    found = keys.merge(block_month.reset_index(), on=["address", "lease_commence_date"], how="left")
    return pd.Series(found["lease_start_month"].to_numpy(), index=df.index)


def add_lease_features(df: pd.DataFrame, fallback_month: int = 7) -> pd.DataFrame:
    """Published lease from 2017 (month-precise); derived from block start months before that."""
    df = df.copy()
    published = df.get("remaining_lease", pd.Series(np.nan, index=df.index)).apply(parse_remaining_lease)
    df["remaining_lease_published"] = published

    block_month = estimate_block_months(df)
    months = lookup_block_months(df, block_month)
    df["lease_month_source"] = np.where(months.notna(), "block", "fallback")
    df["lease_start_month"] = months.fillna(fallback_month).astype(int)

    derived = derive_remaining_lease(df, df["lease_start_month"])
    use_published = published.notna() & (df["year"] >= PRECISE_LEASE_FROM)  # 2015-16 = whole years only
    df["remaining_lease_years"] = np.where(use_published, published, derived)
    df["lease_source"] = np.where(use_published, "published", "derived")
    df["flat_age_at_sale"] = df["year"] - df["lease_commence_date"]
    return df


def fix_pre_lease_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Sales recorded before the lease start year: flag them, clip age at 0 and lease at 99."""
    df = df.copy()
    df["pre_lease_sale"] = df["flat_age_at_sale"] < 0
    df["flat_age_at_sale"] = df["flat_age_at_sale"].clip(lower=0)
    df["remaining_lease_years"] = df["remaining_lease_years"].clip(upper=LEASE_YEARS)
    return df


# ---------- Price and anomalies ----------
def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["price_per_sqm"] = df["resale_price"] / df["floor_area_sqm"]
    return df


def flag_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Flag the 24 identical-price sales at Blk 5 Changi Village Rd (Jan-May 2009)."""
    df = df.copy()
    mask = ((df["block"] == "5")
            & (df["street_name"] == "CHANGI VILLAGE RD")
            & (df["flat_type"] == "3 ROOM")
            & (df["resale_price"] == 177000)
            & (df["month"].between("2009-01-01", "2009-05-31")))
    df["anomaly_flag"] = mask
    return df


# ---------- Pipeline ----------
def clean_all(raw_dir: Path, fallback_month: int = 7) -> pd.DataFrame:
    """Run the full cleaning pipeline."""
    df = load_and_combine(raw_dir)
    df = add_dates(df)
    df = standardise_categories(df)
    df = add_address(df)
    df = storey_midpoint(df)
    df = add_lease_features(df, fallback_month)
    df = fix_pre_lease_sales(df)
    df = add_price_features(df)
    df = flag_anomalies(df)
    return df.drop(columns=["remaining_lease"])