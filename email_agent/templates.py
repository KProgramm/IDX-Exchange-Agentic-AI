"""
Week 11: the three email templates. Each returns {"template", "subject", "body"} as plain text and reads its
numbers from the existing modules, so an email can't say anything the other agents wouldn't.

    market_report(city)                       weekly market report      market/stats.py
    property_card(listing_id)                 property summary card     recommend/recommend.py (target + comps)
    recommendation_digest(listing_id, top_k)  recommendation digest     recommend/recommend.py

At most MAX_ROWS (50) rows of any query go into an email: trend months and recommendations pass through
cap_rows(), and top_k is clamped before the recommender is called.
"""

from datetime import date

from email_agent.agent import MAX_ROWS, cap_rows

FOOTER = "\n\nPrepared by your IDX real estate assistant. Figures are from the MLS data on hand, not a quote or an appraisal."


class NoDataError(Exception):
    """Nothing to put in the email (no sold data for the city, unknown listing). The message is user-safe."""


def _money(v):
    return f"${v:,.0f}" if v is not None else "n/a"


def _num(v, digits=0, suffix=""):
    return f"{v:,.{digits}f}{suffix}" if v is not None else "n/a"


# ---------------------------------------------------------------- weekly market report

def market_report(city, property_subtype=None):
    from market import stats

    subtype = property_subtype or stats.DEFAULT_SUBTYPE
    summary = stats.city_summary(city, subtype)
    trend = stats.price_trend(city, subtype)
    if not summary.get("has_data", True) or not trend.get("has_data", True):
        raise NoDataError(summary.get("message") or trend.get("message") or f"No sold data for {city}.")
    from orchestrator.orchestrator import _trend_headline  # lazy: the orchestrator imports this package's agent

    lines = [
        f"Weekly market report: {summary['city']} ({summary['property_subtype']})",
        f"Sold data: {summary.get('data_start')} to {summary['window_end']} ({summary.get('months_covered')} months)",
        "",
        "Headline",
        f"  {_trend_headline(trend)}",
        "",
        "Snapshot",
        f"  Homes sold:            {summary['sold_count']:,}",
        f"  Median sold price:     {_money(summary['median_close_price'])}",
        f"  Average sold price:    {_money(summary['avg_close_price'])}",
        f"  Average price/sqft:    {_money(summary.get('avg_price_per_sqft'))}",
        f"  Average days on market: {_num(summary.get('avg_dom'))}",
        f"  List-to-close:         {_num(summary.get('list_to_close_pct'), 1, '%')}",
        "",
    ]
    from market.stats import month_completeness

    flagged = list(zip(trend["trend"], month_completeness(trend)))[-12:]
    flagged = cap_rows(flagged)  # last 12 months, never more than MAX_ROWS rows
    partial = [m["month"] for m, ok in flagged if not ok]
    lines.append(f"Monthly trend (last {len(flagged)} months" + (f"; * = partial month: sold data runs {trend.get('data_start')} to {trend.get('window_end')})" if partial else ")"))
    lines.append(f"  {'Month':<9}{'Sales':>6}{'Avg price':>13}{'vs prior mo.':>14}")
    for m, ok in flagged:
        mom = f"{m['mom_pct']:+.1f}%" if m.get("mom_pct") is not None else "-"
        lines.append(f"  {m['month'] + ('' if ok else '*'):<9}{m['sales']:>6}{_money(m['avg_price']):>13}{mom:>14}")
    try:
        inv = stats.inventory(city, subtype)
        if inv.get("has_data", True):
            from market.cli import format_inventory

            lines += ["", "Inventory", *["  " + ln.strip() for ln in format_inventory(inv).splitlines()[:6]]]
    except Exception:  # inventory is a bonus section; the report is still good without it
        pass
    return {
        "template": "market_report",
        "subject": f"{summary['city']} market report: {date.today():%b %d, %Y}",
        "body": "\n".join(lines) + FOOTER,
    }


# ---------------------------------------------------------------- property card and digest

def _facts(c):
    beds = f"{c['beds']:g}" if c.get("beds") is not None else "?"
    baths = f"{c['baths']:g}" if c.get("baths") is not None else "?"
    sqft = f"{c['sqft']:,.0f} sqft" if c.get("sqft") else "sqft n/a"
    dom = f"{c['days_on_market']:g} days on market" if c.get("days_on_market") is not None else "days on market n/a"
    return f"{_money(c.get('price'))} | {beds} bd / {baths} ba | {sqft} | {dom}"


def _comps(c):
    comps = c.get("comps") or {}
    if comps.get("status") == "ok":
        return (f"Sold comps: {comps['verdict']}; {comps['comp_count']} similar sales imply {_money(comps['comp_price'])} "
                f"vs the {_money(comps['list_price'])} list price ({comps['delta_pct']:+.1f}%)")
    return "Sold comps: not enough comparable sales to judge the price"


def _recommend(listing_id, top_k):
    from recommend.recommend import recommend

    try:
        return recommend(int(listing_id), top_k=max(1, min(int(top_k), MAX_ROWS)))
    except ValueError as e:
        raise NoDataError(str(e)) from None


def property_card(listing_id):
    res = _recommend(listing_id, 1)
    t = res["target"]
    window = res.get("comp_window")
    lines = [
        "Property summary", "",
        t["address"],
        f"  {_facts(t)}",
        f"  Type: {t.get('type') or 'n/a'}",
        f"  {_comps(t)}",
    ]
    if window:
        lines.append(f"  Comps use sales from {window['start']} to {window['end']}.")
    return {"template": "property_card", "subject": f"Property summary: {t['address'].split(',')[0]}",
            "body": "\n".join(lines) + FOOTER}


def recommendation_digest(listing_id, top_k=5):
    res = _recommend(listing_id, top_k)
    t = res["target"]
    recs = cap_rows(res["recommendations"])
    lines = [f"Homes similar to {t['address']}", f"  {_facts(t)}", "", f"Top {len(recs)} matches", ""]
    for n, r in enumerate(recs, 1):
        lines += [f"{n}. {r['address']}", f"   {_facts(r)}", f"   {_comps(r)}", ""]
    window = res.get("comp_window")
    if window:
        lines.append(f"Comps use sales from {window['start']} to {window['end']}.")
    return {"template": "recommendation_digest", "subject": f"{len(recs)} homes like {t['address'].split(',')[0]}",
            "body": "\n".join(lines).rstrip() + FOOTER}
