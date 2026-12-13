"""Point-in-time queries, eligibility and retrieval metrics."""
from math import log2

import polars as pl

DAY = 86_400_000_000
HOUR = DAY // 24
LOOKBACK = 6 * HOUR
T = "event_time_offset_us"
GROUP = ["microcat_id", "region_id"]
PAIR = ["user_id", "item_id"]
QUERY_ITEM = ["request_id", "item_id"]
CONTACT = "first_text_message"
DISCOUNT = [1 / log2(rank + 1) for rank in range(1, 11)]
IDEAL = [sum(DISCOUNT[:n]) for n in range(11)]


def collect(query):
    return query.collect(engine="streaming")


def pseudo_requests(history, cutoff):
    return collect(
        history.filter(pl.col(T).is_between(cutoff - LOOKBACK, cutoff, closed="left")
                       & (pl.col("event_type") == "view"))
        .drop_nulls(GROUP)
        .sort([*PAIR, T, *GROUP])
        .group_by(PAIR).last()
        .rename({"item_id": "anchor", T: "anchor_us"})
        .sort(["user_id", "anchor"])
        .with_row_index("request_id")
        .with_columns(pl.col("request_id").cast(pl.String))
        .select("request_id", "user_id", "anchor", "anchor_us", *GROUP)
    )


def context(user_history, queries, cutoff):
    past = user_history.filter(pl.col(T) < cutoff)
    contacts = collect(past.filter(pl.col("event_type") == CONTACT).select(PAIR).unique())
    seen = collect(
        past.filter(pl.col("event_type").is_in(["view", "favorite"]))
        .join(queries.lazy(), on=["user_id", *GROUP])
        .filter((pl.col(T) < pl.col("anchor_us")) & (pl.col("item_id") != pl.col("anchor")))
        .group_by(QUERY_ITEM)
        .agg(pl.col(T).max().alias("last_seen"))
    )
    return seen, contacts


def eligible(items, queries, state, contacts):
    return (items.join(queries.lazy().select("request_id", "user_id", "anchor", *GROUP), on="request_id")
            .filter(pl.col("item_id") != pl.col("anchor"))
            .join(contacts.lazy(), on=PAIR, how="anti")
            .join(state.lazy(), on=["item_id", *GROUP], how="semi")
            .drop("user_id", "anchor", *GROUP))


def target_contacts(history, queries, cutoff):
    return collect(
        history.filter(pl.col(T).is_between(cutoff, cutoff + DAY, closed="left")
                       & (pl.col("event_type") == CONTACT))
        .select(PAIR).unique()
        .join(queries.lazy().select("request_id", "user_id"), on="user_id")
        .select(QUERY_ITEM)
    )


def user_bucket():
    hashed = pl.col("user_id").hash(seed=42)
    return (hashed % 100) * 10 + ((hashed // 100) % 10)
