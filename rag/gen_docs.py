"""
Generate the two source documents the RAG index needs that don't come from a PDF.

    data/docs/schema_reference.md    DESCRIBE of both tables + the field meanings the code already uses
    data/docs/market_summaries.md    Week 5 stats for the top 25 cities (by sold count), real data window stated

Both are written to DOCS_DIR (outside the repo, next to the IDX PDFs). Blocks are separated by blank
lines and each block becomes one chunk, so every block is written to stand on its own.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db.connection import query  # noqa: E402
from market.stats import DEFAULT_SUBTYPE, _data_window, city_summary, inventory  # noqa: E402

DOCS_DIR = Path.home() / "Desktop" / "developer" / "idx" / "data" / "docs"
TOP_CITIES = 25
SUMMARY_MONTHS = 12

# Meanings that are already written down in this repo (README.md, search/, market/, recommend/).
# Anything not listed here is deliberately not given a meaning.
LEGACY_MEANINGS = [
    ("L_SystemPrice", "listing price in dollars (an int)"),
    ("L_Keyword2", "bedrooms (an int)"),
    ("LM_Dec_3", "bathrooms (decimal, e.g. 2.5)"),
    ("LM_Int2_3", "living area in square feet; NULL or 0 means unknown"),
    ("L_City", "city"),
    ("L_Address", "street address"),
    ("L_Zip", "ZIP code (some values are ZIP+4)"),
    ("L_State", "state"),
    ("L_Type_", "property subtype, e.g. SingleFamilyResidence, Condominium, Townhouse"),
    ("L_Class", "property class; every row is Residential"),
    ("L_Status", "legacy listing status; the filter used for active listings is L_Status = 'Active'"),
    ("L_ListingID", "listing id; joins to california_sold.ListingKey"),
    ("L_Remarks", "agent-written listing remarks (free text), the source for semantic search"),
    ("PoolPrivateYN / ViewYN", "stored as the string '1' for yes; '' or NULL means no or unknown"),
]
LEGACY_TO_RESO = [
    ("L_SystemPrice", "ListPrice / ClosePrice"),
    ("L_Keyword2", "BedroomsTotal"),
    ("LM_Dec_3", "BathroomsTotalInteger"),
    ("LM_Int2_3", "LivingArea"),
    ("L_City", "City"),
    ("L_Address", "UnparsedAddress"),
    ("L_Zip", "PostalCode"),
    ("L_State", "StateOrProvince"),
    ("L_Type_", "PropertySubType"),
    ("L_ListingID", "ListingKey"),
]


def _columns(table):
    return query(f"DESCRIBE {table}")


def _column_blocks(table, cols, note):
    # One chunk per table, so a "what columns" question gets every name from a single hit. The
    # embedding only sees the first ~256 tokens (the header), but the whole text goes to the LLM.
    names = [c["Field"] for c in cols]
    return [
        f"Columns in the {table} table: the {table} table has {len(names)} columns. "
        f"{note} Column names: " + ", ".join(names) + "."
    ]


def build_schema_reference():
    sold, rets = _columns("california_sold"), _columns("rets_property")
    sold_types = ", ".join(f"{c['Field']} ({c['Type']})" for c in sold if c["Field"] in
                           ("ListingKey", "CloseDate", "ClosePrice", "ListPrice", "DaysOnMarket", "LivingArea", "PostalCode"))
    window = _data_window(SUMMARY_MONTHS)
    span = f"{window[3]} to {window[1]}" if window else "an unknown date range"
    blocks = ["# Schema reference (rets_property and california_sold)"]

    blocks.append(
        "california_sold: sold-property table, one row per closed sale, about 98,000 rows; the real sale dates run " + span + ". "
        "Used for market statistics and comps. Its columns follow Trestle RESO Data Dictionary names almost "
        "entirely (ClosePrice, CloseDate, BedroomsTotal, LivingArea, City, PostalCode...), so the Trestle "
        "metadata documentation defines them. There is no StandardStatus column: every row is a closed sale. "
        "Holds Residential properties only. Types: " + sold_types + ". "
        "CloseDate is stored as text, and a few rows have typo dates (2028, 2072) that stats code ignores."
    )
    blocks += _column_blocks("california_sold", sold, "Names follow Trestle RESO field names; every column is listed here.")

    blocks.append(
        "rets_property: active-listings table, about 55,000 rows, all Residential and Active. Used for search "
        "and recommendations. Its core fields use IDX legacy naming that is NOT in the Trestle metadata "
        "documentation, while the remaining columns use Trestle RESO names. Some columns are defined only "
        "here: see the legacy field meanings and legacy-to-RESO mapping below."
    )
    blocks.append(
        "rets_property legacy field meanings (IDX legacy names, not in Trestle): "
        + "; ".join(f"{k} = {v}" for k, v in LEGACY_MEANINGS[:7]) + "."
    )
    blocks.append(
        "rets_property legacy field meanings, continued: "
        + "; ".join(f"{k} = {v}" for k, v in LEGACY_MEANINGS[7:]) + ". "
        "L_Keyword1, L_Keyword5, L_Keyword7 and LM_char10_70 are also legacy columns; their meaning is not "
        "documented in this project."
    )
    blocks.append(
        "Legacy rets_property column to RESO name used in california_sold: "
        + "; ".join(f"{a} is {b}" for a, b in LEGACY_TO_RESO) + ". "
        "The two tables join on rets_property.L_ListingID = california_sold.ListingKey, or by city/ZIP."
    )
    blocks += _column_blocks("rets_property", rets, "Core fields use IDX legacy names (L_SystemPrice, L_Keyword2, LM_Dec_3, LM_Int2_3, L_City, L_Address...); the rest follow Trestle.")
    return "\n\n".join(blocks) + "\n"


def _money(v):
    return f"${v:,.0f}" if v is not None else "n/a"


def build_market_summaries():
    window = _data_window(SUMMARY_MONTHS)
    if window is None:
        raise RuntimeError("california_sold has no usable sales.")
    start = window[0]
    top = query(
        "SELECT City, COUNT(*) AS n FROM california_sold "
        "WHERE PropertyType = 'Residential' AND PropertySubType = %s AND ClosePrice > 0 "
        "AND CloseDate > %s AND CloseDate <= %s AND City IS NOT NULL AND City <> '' "
        "GROUP BY City ORDER BY n DESC LIMIT %s",
        [DEFAULT_SUBTYPE, start, window[1], TOP_CITIES],
    )
    paras, first = [], None
    for row in top:
        s = city_summary(row["City"], months=SUMMARY_MONTHS)
        if not s["has_data"]:
            continue
        inv = inventory(row["City"], months=SUMMARY_MONTHS)
        first = first or s
        supply = (f" Active listings now: {inv['active_count']:,}; months of supply: "
                  f"{inv['months_of_supply'] if inv['months_of_supply'] is not None else 'n/a'}.") if inv["has_data"] else ""
        paras.append(
            f"Market summary for {s['city']} ({s['property_subtype']} sales, {s['data_start']} to {s['window_end']}, "
            f"{s['months']} months of data): {s['sold_count']:,} sold; average close price {_money(s['avg_close_price'])}, "
            f"median {_money(s['median_close_price'])}; average price per sqft {_money(s['avg_price_per_sqft'])}; "
            f"average days on market {s['avg_dom'] if s['avg_dom'] is not None else 'n/a'}; "
            f"list-to-close ratio {s['list_to_close_pct'] if s['list_to_close_pct'] is not None else 'n/a'}%." + supply
        )
    head = (
        f"# Market summaries, top {len(paras)} cities by sold count\n\n"
        f"These Week 5 market summaries come from california_sold for {DEFAULT_SUBTYPE} sales only. The data window is "
        f"{first['data_start']} to {first['window_end']} ({first['months']} months of data; the last {SUMMARY_MONTHS} "
        "months were requested). List-to-close ratio (the Real Estate Data Analyst Primer calls it the sale-to-list ratio) is ClosePrice / ListPrice, "
        "averaged over sales and shown as a percent; 100% means sold at list price. "
        "Active listings come from rets_property."
    )
    return head + "\n\n" + "\n\n".join(paras) + "\n"


def generate():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"schema_reference.md": build_schema_reference(), "market_summaries.md": build_market_summaries()}
    for name, text in out.items():
        (DOCS_DIR / name).write_text(text)
        print(f"wrote {DOCS_DIR / name} ({len(text):,} chars)")


if __name__ == "__main__":
    generate()
