
"""
Energy Demand Intelligence
Module: AEMO Data Acquisition

Downloads historical Victorian electricity demand
and wholesale price data from AEMO.
"""

from pathlib import Path
from io import BytesIO

import pandas as pd
import requests


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw" / "aemo"

BASE_URL = (
    "https://www.nemweb.com.au"
    "/Reports/CURRENT/WebData/NEM/PRICEANDDEMAND"
)

REGION = "VIC1"
START_YEAR = 2022
END_YEAR = 2025

EXPECTED_COLUMNS = {
    "REGION",
    "SETTLEMENTDATE",
    "TOTALDEMAND",
    "RRP",
}


def download_aemo_data():

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    skipped = 0
    failed = []

    print("Starting AEMO data acquisition...\n")

    with requests.Session() as session:

        for year in range(START_YEAR, END_YEAR + 1):
            for month in range(1, 13):

                filename = (
                    f"PRICE_AND_DEMAND_"
                    f"{year}{month:02d}_{REGION}.CSV"
                )

                url = f"{BASE_URL}/{filename}"
                filepath = DATA_DIR / filename

                if filepath.exists():
                    print(f"[SKIPPED] {filename}")
                    skipped += 1
                    continue

                try:
                    response = session.get(url, timeout=60)
                    response.raise_for_status()

                    df = pd.read_csv(BytesIO(response.content))

                    if df.empty or not EXPECTED_COLUMNS.issubset(df.columns):
                        raise ValueError("Invalid CSV structure")

                    filepath.write_bytes(response.content)

                    print(
                        f"[SUCCESS] {filename} "
                        f"| {len(df):,} records"
                    )

                    downloaded += 1

                except (requests.RequestException, ValueError, OSError) as error:

                    failed.append(filename)
                    print(f"[FAILED] {filename}: {error}")

    print("\n" + "=" * 50)
    print("AEMO DATA ACQUISITION SUMMARY")
    print("=" * 50)

    print(f"Region:           {REGION}")
    print(f"Period:           {START_YEAR}-{END_YEAR}")
    print(f"Files downloaded: {downloaded}")
    print(f"Files skipped:    {skipped}")
    print(f"Files failed:     {len(failed)}")
    print(f"Files available:  {len(list(DATA_DIR.glob('*.CSV')))}")
    print(f"Storage location: {DATA_DIR}")

    if failed:
        print("\nFailed files:")
        for filename in failed:
            print(f" - {filename}")

        raise SystemExit(1)


if __name__ == "__main__":
    download_aemo_data()