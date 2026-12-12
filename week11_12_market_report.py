import pandas as pd
from pathlib import Path

folder = Path(__file__).resolve().parent

sold = pd.read_csv(
    folder / "CRMLSSold2024_2026_week7_clean.csv",
    low_memory=False
)

listings = pd.read_csv(
    folder / "CRMLSListing2024_2026_week7_clean.csv",
    low_memory=False
)

county = "Orange"

sold = sold[
    (sold["CountyOrParish"].astype(str).str.strip().str.lower() == county.lower())
    & (sold["PropertyType"] == "Residential")
].copy()

listings = listings[
    (listings["CountyOrParish"].astype(str).str.strip().str.lower() == county.lower())
    & (listings["PropertyType"] == "Residential")
].copy()

sold["CloseDate"] = pd.to_datetime(
    sold["CloseDate"], errors="coerce"
)

listings["ListingContractDate"] = pd.to_datetime(
    listings["ListingContractDate"], errors="coerce"
)

sold = sold[
    (sold["CloseDate"] >= "2024-01-01")
    & (sold["CloseDate"] < "2026-10-01")
].copy()

listings = listings[
    (listings["ListingContractDate"] >= "2024-01-01")
    & (listings["ListingContractDate"] < "2026-10-01")
].copy()

if sold.empty or listings.empty:
    raise ValueError("No matching records. Check county names.")

for col in [
    "ClosePrice",
    "OriginalListPrice",
    "LivingArea",
    "DaysOnMarket"
]:
    sold[col] = pd.to_numeric(sold[col], errors="coerce")

sold["PricePerSqFt"] = (
    sold["ClosePrice"] / sold["LivingArea"].where(
        sold["LivingArea"] > 0
    )
)

sold["CloseToListRatio"] = (
    sold["ClosePrice"] / sold["OriginalListPrice"].where(
        sold["OriginalListPrice"] > 0
    )
)

sold["CloseToListRatio"] = sold["CloseToListRatio"].where(
    sold["CloseToListRatio"].between(0.5, 1.5)
)

sold["Year"] = sold["CloseDate"].dt.year
sold["Month"] = sold["CloseDate"].dt.to_period("M")

listings["Year"] = listings["ListingContractDate"].dt.year
listings["Month"] = listings["ListingContractDate"].dt.to_period("M")

print("\nORANGE COUNTY MARKET INTELLIGENCE REPORT")
print("January 2024 - September 2026")

print("\nMARKET OVERVIEW")
print("Total closed sales:", f"{len(sold):,}")
print("Total new listings:", f"{len(listings):,}")
print("Median close price:", f"${sold['ClosePrice'].median():,.2f}")
print("Average days on market:", round(sold["DaysOnMarket"].mean(), 2))

print("\nPRICING TRENDS")
print("Median price per square foot:", f"${sold['PricePerSqFt'].median():,.2f}")
print("Average close-to-original-list ratio:", f"{sold['CloseToListRatio'].mean():.2%}")
print("Total sales volume:", f"${sold['ClosePrice'].sum():,.2f}")

annual = sold.groupby("Year").agg(
    MedianClosePrice=("ClosePrice", "median"),
    AverageDaysOnMarket=("DaysOnMarket", "mean"),
    MedianPricePerSqFt=("PricePerSqFt", "median"),
    AverageCloseToListRatio=("CloseToListRatio", "mean"),
    ClosedSales=("ClosePrice", "size"),
    SalesVolume=("ClosePrice", "sum")
)

annual["NewListings"] = listings.groupby("Year").size()

print("\nANNUAL MARKET SUMMARY")
print(annual.round(2).to_string())

sold_ytd = sold[sold["CloseDate"].dt.month <= 9]
listings_ytd = listings[listings["ListingContractDate"].dt.month <= 9]

ytd = sold_ytd.groupby("Year").agg(
    MedianClosePrice=("ClosePrice", "median"),
    AverageDaysOnMarket=("DaysOnMarket", "mean"),
    MedianPricePerSqFt=("PricePerSqFt", "median"),
    AverageCloseToListRatio=("CloseToListRatio", "mean"),
    ClosedSales=("ClosePrice", "size"),
    SalesVolume=("ClosePrice", "sum")
)

ytd["NewListings"] = listings_ytd.groupby("Year").size()

print("\nJANUARY-SEPTEMBER COMPARISON")
print(ytd.round(2).to_string())

monthly = sold.groupby("Month").agg(
    MedianClosePrice=("ClosePrice", "median"),
    AverageDaysOnMarket=("DaysOnMarket", "mean"),
    MedianPricePerSqFt=("PricePerSqFt", "median"),
    AverageCloseToListRatio=("CloseToListRatio", "mean"),
    ClosedSales=("ClosePrice", "size"),
    SalesVolume=("ClosePrice", "sum")
)

monthly["NewListings"] = listings.groupby("Month").size()

print("\nMONTHLY MARKET SUMMARY")
print(monthly.round(2).to_string())

agents = sold.groupby("ListAgentFullName").agg(
    SalesVolume=("ClosePrice", "sum"),
    UnitsSold=("ClosePrice", "size")
)

offices = sold.groupby("ListOfficeName").agg(
    SalesVolume=("ClosePrice", "sum"),
    UnitsSold=("ClosePrice", "size")
)

print("\nTOP 5 AGENTS BY SALES VOLUME")
print(agents.nlargest(5, "SalesVolume").round(2).to_string())

print("\nTOP 5 AGENTS BY UNITS SOLD")
print(agents.nlargest(5, "UnitsSold").round(2).to_string())

print("\nTOP 5 OFFICES BY SALES VOLUME")
print(offices.nlargest(5, "SalesVolume").round(2).to_string())

print("\nTOP 5 OFFICES BY UNITS SOLD")
print(offices.nlargest(5, "UnitsSold").round(2).to_string())

annual.to_csv(folder / "week12_annual_market_summary.csv")
ytd.to_csv(folder / "week12_ytd_market_summary.csv")
monthly.to_csv(folder / "week12_monthly_market_summary.csv")

print("\nMarket analysis completed successfully.")
