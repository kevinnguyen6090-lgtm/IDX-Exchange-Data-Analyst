import pandas as pd
from pathlib import Path

folder = Path(__file__).resolve().parent

sold = pd.read_csv(
    folder / "CRMLSSold2024_2026_week7_clean.csv",
    low_memory=False,
    dtype={"PostalCode": str}
)

print("Original sold dataset:", sold.shape)

sold = sold[sold["PropertyType"] == "Residential"].copy()

sold["CloseDate"] = pd.to_datetime(
    sold["CloseDate"], errors="coerce"
)

sold = sold[
    sold["CloseDate"].between("2024-01-01", "2026-09-30")
].copy()

sold["CloseMonth"] = (
    sold["CloseDate"].dt.to_period("M").dt.to_timestamp()
)

sold["ClosePrice"] = pd.to_numeric(
    sold["ClosePrice"], errors="coerce"
)

sold = sold[sold["ClosePrice"] > 0].copy()

columns = [
    "CloseDate",
    "CloseMonth",
    "ClosePrice",
    "City",
    "CountyOrParish",
    "PostalCode",
    "PropertyType",
    "PropertySubType",
    "ListAgentFullName",
    "ListOfficeName"
]

competitive = sold[columns].copy()

for col in [
    "City",
    "CountyOrParish",
    "PropertySubType",
    "ListAgentFullName",
    "ListOfficeName"
]:
    competitive[col] = (
        competitive[col]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )

competitive["PostalCode"] = (
    competitive["PostalCode"]
    .astype("string")
    .str.strip()
    .str.replace(r"\.0$", "", regex=True)
    .str.extract(r"^(\d{5})(?:-\d{4})?$", expand=False)
    .replace("00000", pd.NA)
)

competitive["UnitsSold"] = 1
competitive["SalesVolume"] = competitive["ClosePrice"]

agent_summary = (
    competitive.groupby("ListAgentFullName")
    .agg(
        SalesVolume=("SalesVolume", "sum"),
        UnitsSold=("UnitsSold", "sum")
    )
    .reset_index()
)

office_summary = (
    competitive.groupby("ListOfficeName")
    .agg(
        SalesVolume=("SalesVolume", "sum"),
        UnitsSold=("UnitsSold", "sum")
    )
    .reset_index()
)

top_agents_volume = agent_summary.nlargest(
    100, "SalesVolume"
)

top_agents_units = agent_summary.nlargest(
    100, "UnitsSold"
)

top_offices_volume = office_summary.nlargest(
    100, "SalesVolume"
)

top_offices_units = office_summary.nlargest(
    100, "UnitsSold"
)

zip_summary = (
    competitive.groupby(["CloseMonth", "PostalCode"])
    .agg(
        MedianClosePrice=("ClosePrice", "median"),
        HomesSold=("UnitsSold", "sum")
    )
    .reset_index()
)

competitive.to_csv(
    folder / "week8_competitive_tableau.csv",
    index=False
)

print("\nCompetitive Analysis dataset created")
print("Total records:", len(competitive))
print("Total columns:", len(competitive.columns))
print("Total months:", competitive["CloseMonth"].nunique())

print("\nDate range:")
print(competitive["CloseDate"].min())
print(competitive["CloseDate"].max())

print("\nUnique listing agents:")
print(competitive["ListAgentFullName"].nunique())

print("\nUnique listing offices:")
print(competitive["ListOfficeName"].nunique())

print("\nUnique ZIP codes:")
print(competitive["PostalCode"].nunique())

print("\nMissing values:")
print(competitive.isna().sum())

print("\nTop agents by sales volume:")
print(top_agents_volume.head(5).to_string(index=False))

print("\nTop agents by units sold:")
print(top_agents_units.head(5).to_string(index=False))

print("\nTop offices by sales volume:")
print(top_offices_volume.head(5).to_string(index=False))

print("\nTop offices by units sold:")
print(top_offices_units.head(5).to_string(index=False))

print("\nZIP code summary:")
print(zip_summary.head().to_string(index=False))

print("\nTotal sales volume:")
print(f"${competitive['SalesVolume'].sum():,.2f}")

print("\nTotal units sold:")
print(competitive["UnitsSold"].sum())

print("\nFile saved: week8_competitive_tableau.csv")
print("Competitive Analysis preparation complete")