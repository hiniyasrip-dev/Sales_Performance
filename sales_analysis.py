"""
Sales Performance Analysis
Kinetrexa Software Pvt. Ltd. - Data Analytics Internship
Task 1: Sales Performance Dashboard

Expected input:
    A CSV or Excel sales dataset containing fields equivalent to:
    Order Date, Sales, Order ID, Customer ID, Category, Sub-Category,
    Product Name, Region, Ship Mode.

Usage:
    python sales_analysis.py path/to/your_dataset.csv

The script cleans the data and produces KPI summaries and CSV outputs
that can be used to validate/build the Power BI Sales Performance Dashboard.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


def load_data(file_path: str | Path) -> pd.DataFrame:
    """Load CSV/XLS/XLSX data."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    raise ValueError("Supported formats are CSV, XLS, and XLSX.")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names while preserving the original data."""
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    return df


def find_column(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    """Find a column using case-insensitive matching."""
    lookup = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    if required:
        raise ValueError(
            f"Required column not found. Expected one of: {', '.join(candidates)}"
        )

    return None


def prepare_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str | None]]:
    """Identify important columns, clean values, and create Year/Month fields."""
    df = normalize_columns(df)

    cols = {
        "order_date": find_column(df, ["Order Date", "OrderDate", "Date"]),
        "sales": find_column(df, ["Sales", "Revenue", "Total Sales"]),
        "order_id": find_column(df, ["Order ID", "OrderID", "Order Id"]),
        "customer_id": find_column(
            df, ["Customer ID", "CustomerID", "Customer Id"], required=False
        ),
        "category": find_column(df, ["Category"], required=False),
        "sub_category": find_column(
            df, ["Sub-Category", "Sub Category", "SubCategory"], required=False
        ),
        "product_name": find_column(
            df, ["Product Name", "ProductName"], required=False
        ),
        "region": find_column(df, ["Region"], required=False),
        "ship_mode": find_column(
            df, ["Ship Mode", "ShipMode"], required=False
        ),
    }

    df[cols["order_date"]] = pd.to_datetime(
        df[cols["order_date"]], errors="coerce"
    )
    df[cols["sales"]] = pd.to_numeric(df[cols["sales"]], errors="coerce")

    # Remove rows where the fields required for sales analysis are unusable.
    df = df.dropna(subset=[cols["order_date"], cols["sales"]]).copy()

    # Standardize text fields used in grouping.
    for key in [
        "order_id",
        "customer_id",
        "category",
        "sub_category",
        "product_name",
        "region",
        "ship_mode",
    ]:
        column = cols[key]
        if column:
            df[column] = df[column].astype(str).str.strip()

    df["Year"] = df[cols["order_date"]].dt.year
    df["Month"] = df[cols["order_date"]].dt.month
    df["Month Name"] = df[cols["order_date"]].dt.strftime("%B")
    df["Year-Month"] = df[cols["order_date"]].dt.to_period("M").astype(str)

    return df, cols


def calculate_kpis(df: pd.DataFrame, cols: dict[str, str | None]) -> pd.DataFrame:
    """Calculate the headline dashboard KPIs."""
    order_col = cols["order_id"]
    customer_col = cols["customer_id"]

    kpis = {
        "Total Sales": df[cols["sales"]].sum(),
        "Total Orders": df[order_col].nunique(),
        "Average Order Value": df.groupby(order_col)[cols["sales"]].sum().mean(),
    }

    if customer_col:
        kpis["Total Customers"] = df[customer_col].nunique()

    return pd.DataFrame(
        {"Metric": list(kpis.keys()), "Value": list(kpis.values())}
    )


def grouped_sales(
    df: pd.DataFrame, group_column: str | None, sales_column: str
) -> pd.DataFrame:
    """Return sales aggregated by a dimension."""
    if not group_column:
        return pd.DataFrame()

    result = (
        df.groupby(group_column, dropna=False)[sales_column]
        .sum()
        .reset_index()
        .sort_values(sales_column, ascending=False)
    )

    return result


def run_analysis(df: pd.DataFrame, cols: dict[str, str | None], output_dir: Path) -> None:
    """Create all analysis outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    sales_col = cols["sales"]

    # Headline KPIs
    calculate_kpis(df, cols).to_csv(output_dir / "kpis.csv", index=False)

    # Monthly trend
    monthly = (
        df.groupby(["Year", "Month", "Month Name", "Year-Month"])[sales_col]
        .sum()
        .reset_index()
        .sort_values(["Year", "Month"])
    )
    monthly.to_csv(output_dir / "sales_by_month.csv", index=False)

    # Dimension analyses
    analyses = {
        "sales_by_category.csv": cols["category"],
        "sales_by_sub_category.csv": cols["sub_category"],
        "sales_by_region.csv": cols["region"],
        "sales_by_ship_mode.csv": cols["ship_mode"],
        "sales_by_product.csv": cols["product_name"],
    }

    for filename, column in analyses.items():
        result = grouped_sales(df, column, sales_col)
        if not result.empty:
            result.to_csv(output_dir / filename, index=False)

    # Cleaned dataset
    df.to_csv(output_dir / "cleaned_sales_data.csv", index=False)

    # Top products
    if cols["product_name"]:
        top_products = grouped_sales(df, cols["product_name"], sales_col).head(10)
        top_products.to_csv(output_dir / "top_10_products.csv", index=False)

    # Data-quality summary
    quality = pd.DataFrame(
        {
            "Metric": [
                "Rows after cleaning",
                "Columns",
                "Missing values",
                "Duplicate rows",
                "Minimum order date",
                "Maximum order date",
            ],
            "Value": [
                len(df),
                len(df.columns),
                int(df.isna().sum().sum()),
                int(df.duplicated().sum()),
                df[cols["order_date"]].min(),
                df[cols["order_date"]].max(),
            ],
        }
    )
    quality.to_csv(output_dir / "data_quality_summary.csv", index=False)


def print_summary(df: pd.DataFrame, cols: dict[str, str | None]) -> None:
    """Print a concise dashboard-style summary to the terminal."""
    kpis = calculate_kpis(df, cols)

    print("\n" + "=" * 60)
    print("SALES PERFORMANCE ANALYSIS")
    print("=" * 60)

    for _, row in kpis.iterrows():
        value = row["Value"]
        if row["Metric"] == "Total Sales" or row["Metric"] == "Average Order Value":
            print(f"{row['Metric']}: {value:,.2f}")
        else:
            print(f"{row['Metric']}: {value:,.0f}")

    print("\nDate Range:")
    print(f"  {df[cols['order_date']].min().date()} to {df[cols['order_date']].max().date()}")

    if cols["category"]:
        top_category = grouped_sales(df, cols["category"], cols["sales"]).iloc[0]
        print(f"\nTop Category: {top_category[cols['category']]}")

    if cols["sub_category"]:
        top_sub = grouped_sales(df, cols["sub_category"], cols["sales"]).iloc[0]
        print(f"Top Sub-Category: {top_sub[cols['sub_category']]}")

    if cols["region"]:
        top_region = grouped_sales(df, cols["region"], cols["sales"]).iloc[0]
        print(f"Top Region: {top_region[cols['region']]}")

    if cols["product_name"]:
        top_product = grouped_sales(df, cols["product_name"], cols["sales"]).iloc[0]
        print(f"Top Product: {top_product[cols['product_name']]}")

    print("=" * 60)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python sales_analysis.py <dataset.csv|dataset.xlsx>")
        sys.exit(1)

    input_file = Path(sys.argv[1])
    output_dir = Path("sales_analysis_output")

    try:
        raw_df = load_data(input_file)
        df, cols = prepare_data(raw_df)
        run_analysis(df, cols, output_dir)
        print_summary(df, cols)
        print(f"\nAnalysis files saved to: {output_dir.resolve()}")

    except Exception as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
