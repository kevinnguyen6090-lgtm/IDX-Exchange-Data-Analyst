
import pandas as pd

sold = pd.read_csv(
    "CRMLSSold2024_2026_week7_clean.csv",
    low_memory=False
)

listing = pd.read_csv(
    "CRMLSListing2024_2026_week7_clean.csv",
    low_memory=False
)

print("Sold dataset:", sold.shape)
print("Listing dataset:", listing.shape)

print("\nSold property types:")
if "PropertyType" in sold.columns:
    print(sold["PropertyType"].value_counts(dropna=False))
else:
    print("PropertyType column not found")

print("\nListing property types:")
if "PropertyType" in listing.columns:
    print(listing["PropertyType"].value_counts(dropna=False))
else:
    print("PropertyType column not found")

print("\nSold date columns:")
print([c for c in sold.columns if "date" in c.lower()])

print("\nListing date columns:")
print([c for c in listing.columns if "date" in c.lower()])

print("\nAvailable location and property columns:")
print([
    c for c in sold.columns
    if any(
        word in c.lower()
        for word in [
            "city", "county", "postal", "zip",
            "subtype", "agent", "office"
        ]
    )
])


sold["CloseDate"] = pd.to_datetime(
    sold["CloseDate"], errors="coerce"
)

sold["ListingContractDate"] = pd.to_datetime(
    sold["ListingContractDate"], errors="coerce"
)

listing["ListingContractDate"] = pd.to_datetime(
    listing["ListingContractDate"], errors="coerce"
)

print("\nSold date ranges:")
print("CloseDate:", sold["CloseDate"].min(), "to", sold["CloseDate"].max())
print("ListingContractDate:", sold["ListingContractDate"].min(), "to", sold["ListingContractDate"].max())

print("\nListing date ranges:")
print("ListingContractDate:", listing["ListingContractDate"].min(), "to", listing["ListingContractDate"].max())

print("\nAvailable price and market metrics:")
print([
    col for col in sold.columns
    if any(
        word in col.lower()
        for word in ["price", "ratio", "daysonmarket"]
    )
])

print("\nAvailable agent and office identifiers:")
print([
    col for col in sold.columns
    if any(
        word in col.lower()
        for word in ["listagent", "listoffice"]
    )
])


start_date = pd.Timestamp("2024-01-01")
end_date = pd.Timestamp("2026-09-30")

sold_monthly = sold[
    sold["CloseDate"].between(start_date, end_date)
].copy()

listing_monthly = listing[
    listing["ListingContractDate"].between(start_date, end_date)
].copy()

print("\nMonthly closed sales:")
print(
    sold_monthly.groupby(
        sold_monthly["CloseDate"].dt.to_period("M")
    ).size().to_string()
)

print("\nMonthly new listings:")
print(
    listing_monthly.groupby(
        listing_monthly["ListingContractDate"].dt.to_period("M")
    ).size().to_string()
)

print("\nTotal months with closed sales:",
      sold_monthly["CloseDate"].dt.to_period("M").nunique())

print("Total months with new listings:",
      listing_monthly["ListingContractDate"].dt.to_period("M").nunique())


print("\nChecking Tableau fields:")

fields = [
    "ClosePrice",
    "OriginalListPrice",
    "CloseToOriginalListRatio",
    "DaysOnMarket",
    "City",
    "CountyOrParish",
    "PostalCode",
    "PropertySubType",
    "ListAgentFullName",
    "ListOfficeName"
]

for field in fields:
    print(
        field,
        "Sold:", field in sold.columns,
        "Listing:", field in listing.columns
    )

print("\nSample property subtypes:")
print(sold["PropertySubType"].value_counts().head(10))

print("\nMissing location values:")
for field in ["City", "CountyOrParish", "PostalCode"]:
    print(field, sold[field].isna().sum())


market_columns = [
    "CloseDate",
    "ListingContractDate",
    "ClosePrice",
    "OriginalListPrice",
    "CloseToOriginalListRatio",
    "DaysOnMarket",
    "City",
    "CountyOrParish",
    "PostalCode",
    "PropertySubType"
]

sold_tableau = sold_monthly[market_columns].copy()
listing_tableau = listing_monthly[market_columns].copy()

sold_tableau["RecordType"] = "Closed Sale"
listing_tableau["RecordType"] = "New Listing"

sold_tableau["MarketDate"] = sold_tableau["CloseDate"]
listing_tableau["MarketDate"] = listing_tableau["ListingContractDate"]

market_tableau = pd.concat(
    [sold_tableau, listing_tableau],
    ignore_index=True
)

market_tableau["MarketMonth"] = (
    market_tableau["MarketDate"].dt.to_period("M").dt.to_timestamp()
)

market_tableau["PostalCode"] = (
    market_tableau["PostalCode"].astype("string").str.replace(
        r"\.0$", "", regex=True
    )
)

market_tableau.to_csv(
    "week8_market_tableau.csv",
    index=False
)

print("\nTableau market dataset created")
print("Total records:", len(market_tableau))
print(market_tableau["RecordType"].value_counts())
print("Months:", market_tableau["MarketMonth"].nunique())


print("\nClose-to-Original-List Ratio statistics:")
print(sold_monthly["CloseToOriginalListRatio"].describe())

print("\nHighest ratio values:")
print(
    sold_monthly[
        ["ClosePrice", "OriginalListPrice", "CloseToOriginalListRatio"]
    ].sort_values(
        "CloseToOriginalListRatio", ascending=False
    ).head(10)
)

print("\nOriginal listing prices:")
print(sold_monthly["OriginalListPrice"].describe())


ratio = sold_monthly["CloseToOriginalListRatio"]

print("\nRatio quality check:")
print("Missing ratios:", ratio.isna().sum())
print("Ratios below 0.5:", (ratio < 0.5).sum())
print("Ratios above 1.5:", (ratio > 1.5).sum())
print("Ratios above 2.0:", (ratio > 2.0).sum())

valid_ratio = ratio[ratio.between(0.5, 1.5)]

print("\nRatio statistics within 0.5 to 1.5:")
print(valid_ratio.describe())

print("\nPercentage within range:")
print(round(len(valid_ratio) / len(ratio) * 100, 2))
