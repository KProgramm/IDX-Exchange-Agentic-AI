# Schema notes

Which columns each module actually reads, and why. Written from the code (the `SELECT` lists and `WHERE` clauses),
and the counts were measured against the live database when this was written. Both tables are only ever read, with
`SELECT` and every user value passed as a `%s` parameter. No module uses `SELECT *`, so private columns (agent
contacts, `PrivateRemarks`, photo blobs) can't leak into a reply.

Row counts will drift if the data is reloaded. The quirks below are what to check first when a number looks off.

## The two tables

| | `rets_property` | `california_sold` |
|---|---|---|
| What | Listings on the market now | Closed sales |
| Rows | 55,212 | 98,552 |
| Dates | n/a (`ListingContractDate` for ordering) | `CloseDate` 2026-03-18 to 2026-09-17, about 6 months |
| Naming | Legacy RETS names (`L_SystemPrice`, `L_Keyword2`...) | RESO names (`ClosePrice`, `BedroomsTotal`...) |

The code never joins them. A listing is compared with sales by **city + property subtype + square footage**, not by
a key (see `recommend/recommend.py:validate_with_comps`).

Legacy-to-meaning map for `rets_property` (these are the ones the code relies on):

| Column | Meaning | Note |
|---|---|---|
| `L_SystemPrice` | list price | |
| `L_Keyword2` | bedrooms | integer |
| `LM_Dec_3` | bathrooms | decimal, e.g. 2.5 |
| `LM_Int2_3` | living area, sqft | NULL or 0 means unknown |
| `L_Type_` | property subtype (SingleFamilyResidence, Condominium, Townhouse...) | the `california_sold` equivalent is `PropertySubType` |
| `L_Address`, `L_City`, `L_State`, `L_Zip` | address parts | `L_Zip` carries ZIP+4 on 244 rows |
| `PoolPrivateYN`, `ViewYN` | pool / view flag | the string `'1'` for yes; `''` or NULL for no/unknown |

## Columns used per module

### `search/search_listings.py` (Week 3): active listing search

Selected (the "public columns", also reused by the recommender and the semantic search):
`id, L_Address, L_City, L_State, L_Zip, L_Type_, L_SystemPrice, L_Keyword2, LM_Dec_3, LM_Int2_3, AssociationFee,
DaysOnMarket, PoolPrivateYN, ViewYN, PhotoCount`.

Filtered or ordered on: `L_Status = 'Active'`, `L_City`, `L_SystemPrice <=`, `L_Keyword2 >=`, `LM_Dec_3 >=`,
`LM_Int2_3 >=`, `L_Type_`, `PoolPrivateYN`/`ViewYN`, `AssociationFee`; `ORDER BY ListingContractDate DESC, id`.

Why:
- The `id` tie-break makes pagination stable. Without it, page 1 and page 2 can repeat or skip a row.
- A listing with no HOA fee on file (`AssociationFee IS NULL`) still passes an HOA cap, because "no fee listed" is not
  "fee above the cap".
- `pool: false` means `NULL OR <> '1'`, so "no pool" also matches listings that never said either way.
- `MAX_LIMIT = 50` caps any single call.

`get_sold_comps` reads `california_sold`: `UnparsedAddress, City, PropertySubType, BedroomsTotal,
BathroomsTotalInteger, LivingArea, ListPrice, ClosePrice, CloseDate`, filtered on `City`, `PropertyType = 'Residential'`
and a `CloseDate` window (see quirks).

### `market/stats.py` (Week 5): city/ZIP statistics

From `california_sold`: `ClosePrice, ListPrice, LivingArea, DaysOnMarket` (pulled into pandas so the **median** can be
computed, since MySQL has no `MEDIAN()`), `CloseDate` (windowing and monthly grouping), `City`, `PostalCode`
(`LEFT(PostalCode, 5)` for ZIP), `PropertyType = 'Residential'`, `PropertySubType`.

From `rets_property` (inventory only): `L_City`, `StandardStatus`, `L_Type_`, `L_Zip`. Months of supply is
active listings divided by the sold pace, and the pace uses the months of data that really exist, not the 12 requested.

Why:
- One property subtype per call, with Single Family as the default. Condos and houses price very differently, and a
  blended number describes neither. A test checks that condo and SFR medians differ.
- `ClosePrice > 0` is always required; `LivingArea > 0` and `ListPrice > 0` and `DaysOnMarket >= 0` are required only
  for the stats that divide by them, so a bad row drops out of that one average and not the whole summary.
- ZIP is matched on the first 5 characters because some `PostalCode` values are ZIP+4.

### `embeddings/build_index.py`, `embeddings/store.py` (Week 6): semantic search

Read: `id, L_Type_, L_City, L_Keyword2, LM_Dec_3, LM_Int2_3, YearBuilt, L_SystemPrice, L_Remarks`. Each listing becomes
one string, a short structured header followed by the cleaned remarks, e.g.
`SingleFamilyResidence | Irvine | 3 bd | 2 ba | 1,478 sqft | built 1981 | $850,000 <remarks>`.

Why:
- The header comes first because the model truncates at 256 tokens (about 1,000 characters). Long remarks get cut at the
  end, and the structured facts always survive.
- Only listings with `CHAR_LENGTH(L_Remarks) >= 80` are embedded. Shorter remarks have nothing to match on. That is
  436 listings, so the index holds 54,776 vectors, not 55,212.
- `L_Remarks` is read for embedding and shown only on the detail path. It is not part of the public columns.
- There is no `L_Status` filter in the build because every row is Active (see quirks).
- A filtered search ("in Pasadena") first selects the matching ids with the same `WHERE` as the structured search, then ranks
  only those. Listings with no remarks vector (436 short-remark listings) can't appear in description-search results at all.

### `recommend/recommend.py` (Week 7): recommendations and comp check

From `rets_property`: the public columns plus `ParcelNumber` (to tell a relist of the same property from a different
unit in the same building).

From `california_sold`: `ClosePrice, LivingArea`, filtered on `City`, `PropertyType`, `PropertySubType`,
`LivingArea BETWEEN sqft*0.8 AND sqft*1.2`, and the `CloseDate` window.

Why:
- Comps must match the listing's subtype and be within 20% of its living area, so a 900 sqft condo is never priced
  against 3,000 sqft houses. Fewer than 5 comps gives status `insufficient` and no price opinion.
- The comp-implied price is the **median $/sqft of the comps, times the listing's sqft**. The median is used because a
  few outlier sales move a mean a lot at this sample size.
- `L_Type_` is a hard filter on candidates: a condo is never recommended to someone who liked a house.

### `rag/` (Week 8)

No tables. It indexes four documents: two PDFs, a generated schema reference (`DESCRIBE` of both tables plus the
meanings listed above), and a generated market summary (top 25 cities, with the real data window written in).

### Session store (Week 4)

Not a table: one JSON file per user in `.sessions/`. It holds the filter slots (`city, max_price, min_beds, min_baths,
min_sqft, property_type, pool, view, max_hoa`), `last_results` (the rows last shown, which is what "the first one"
resolves against), `last_page`, and a timestamp. Sessions expire after 60 minutes.

## Data quirks

1. **Every `rets_property` row is Active.** `L_Status` has one value across all 55,212 rows. The search still filters
   `L_Status = 'Active'` (and inventory filters `StandardStatus`, also 100% Active), so it stays correct if a future load includes other statuses; the embedding build has no
   status filter. Do not read "no sold or pending listings" as a bug.

2. **Typo `CloseDate`s.** Four sold rows are dated in the future: 2028 (1 row), 2030 (2 rows) and 2072 (1 row). A naive
   `MAX(CloseDate)` returns 2072-06-29 and wrecks every window. Everything that needs "the end of the data" uses
   `MAX(CloseDate) WHERE CloseDate <= CURDATE()`, which is 2026-09-17.

3. **The sold window is about 6 months, not 12 or 24.** The data begins on 2026-03-18, so "last 12 months" really means
   6.0 months of data. Every stats result carries `months_covered`, `data_start` and `window_end`, and anything shown to
   a person uses those dates, never the requested window. Year-over-year needs 13+ months of history and is reported as
   unavailable. (An earlier README said the sold data covered 2021 to 2025. That was wrong.)

4. **Partial edge months.** Because the window starts on the 18th and ends on the 17th, the first and last calendar
   months are incomplete. `month_completeness()` flags a month complete only if the data covers all of it, and the
   price-direction headline compares complete months only, naming any month it leaves out.

5. **Duplicate listings.** `L_ListingID` has 55,209 distinct values across 55,212 rows. More usefully, 902 pairs of
   listings have near-identical remarks (cosine 0.99 or above). The recommender separates two cases: the same property
   relisted (same normalized address and city, and no conflicting parcel number), which is excluded (35 pairs, 70
   listings), and different properties with copied marketing text (867 pairs), which are kept. Different unit numbers
   produce different addresses, so neighbors in the same building are not collapsed.

6. **Placeholder prices.** 18 active listings have `L_SystemPrice < 10,000`. They are real rows with a dummy price. They
   are never given a price score or a comp delta (`MIN_PRICE = 10,000`), and the result says why.

7. **Missing square footage.** 204 active listings and 77 sold rows have NULL or 0 area. Sqft filters exclude them,
   price-per-sqft stats skip them, and the listing's card shows `n/a` rather than 0. A listing with no sqft gets
   status `insufficient` ("no square footage") instead of a made-up comp price.

8. **Two sold rows have no usable `ClosePrice`.** The `ClosePrice > 0` condition excludes them from every statistic.

9. **ZIP+4 in postal codes** (244 `rets_property.L_Zip` values and 527 `california_sold.PostalCode` values are longer than 5
    characters), so ZIP filters compare `LEFT(..., 5)`. And `PoolPrivateYN`/`ViewYN` hold the text `'1'`, not a boolean.

10. **Only `PropertyType = 'Residential'` exists in `california_sold`**, so the filter is a guard, not a selector. The
    meaningful split is `PropertySubType`.
