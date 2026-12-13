"""Candidate fusion and the ordered Y40 feature schema."""
import polars as pl

from .retrieval import ranked
from .validation import GROUP, HOUR, PAIR, QUERY_ITEM, T, collect, eligible

INTEREST = ("view", "favorite")
MARKET = ["user_id", *GROUP]

SOURCES = ("revisit", "directional", "local")
FEATURES = [
    *[f"{source}_{field}" for source in SOURCES for field in ("score", "rank", "present")],
    "source_count", "directional_support", "matching_seeds", "view_count", "view_age_h",
    "favorite_count", "favorite_age_h", "favorited", "repeat_interactions",
    "same_location", "local_contacts_7d", "eligible_group_size",
]


def prefix(events, cutoff):
    return events.filter((pl.col(T) < cutoff) & pl.col("event_type").is_in(INTEREST))


def latest_expr():
    return [pl.col(T).max().alias("latest"),
            pl.col(T).top_k(2).min().alias("previous")]


def last_except_anchor():
    return (pl.when(pl.col("latest") != pl.col("anchor_us")).then(pl.col("latest"))
            .when(pl.col("previous") < pl.col("latest")).then(pl.col("previous")))


def batch_revisit(queries, sample, cutoff, state, contacts):
    # One row per buyer, market and item, with distinct times before the request join.
    market_items = (prefix(sample, cutoff).select(*MARKET, "item_id", T)
                    .drop_nulls(GROUP).unique()
                    .group_by(*MARKET, "item_id").agg(*latest_expr()))
    matches = (queries.lazy().join(market_items, on=MARKET)
               .with_columns(score=last_except_anchor()).drop_nulls("score")
               .select(*QUERY_ITEM, "score"))
    revisit = ranked(eligible(matches, queries, state, contacts), "revisit", ["score"])
    return revisit.with_columns(age_h=(cutoff - pl.col("score")) / HOUR)


def batch_personal(pairs, events, cutoff):
    # Event counts preserve multiplicity. Only the equality join uses the anchor.
    keys = pairs.select(PAIR).unique()
    by_time = (prefix(events, cutoff).join(keys, on=PAIR, how="semi")
               .group_by(*PAIR, "event_type", T).len(name="at_time"))
    totals = by_time.group_by(*PAIR, "event_type").agg(
        pl.col("at_time").sum().alias("count"), *latest_expr())
    exact = by_time.rename({T: "anchor_us"})
    joined = (pairs.join(totals, on=PAIR)
              .join(exact, on=[*PAIR, "event_type", "anchor_us"], how="left")
              .with_columns(count=pl.col("count") - pl.col("at_time").fill_null(0),
                            age=(cutoff - last_except_anchor()) / HOUR))
    return joined.group_by(QUERY_ITEM).agg(
        *[expression for event in INTEREST for expression in (
            pl.col("count").filter(pl.col("event_type") == event).sum().alias(f"{event}_count"),
            pl.col("age").filter(pl.col("event_type") == event).min().alias(f"{event}_age_h"),
        )])


def pool(sources, budget):
    frames = []
    for name, table in sources.items():
        score = 1 / (1 + pl.col("age_h")) if name == "revisit" else pl.col("score")
        fields = [pl.col("rank").alias(f"{name}_rank"), score.alias(f"{name}_score")]
        frames.append(table.lazy().select(*QUERY_ITEM, *fields))
    combined = frames[0]
    for table in frames[1:]:
        combined = combined.join(table, on=QUERY_ITEM, how="full", coalesce=True)
    inverses = {name: (1.0 / (8 + pl.col(f"{name}_rank"))).fill_null(0.0) for name in sources}
    return collect(
        combined.with_columns(
            priority=pl.when(pl.col("revisit_rank").is_not_null()).then(1 + inverses["revisit"])
            .otherwise(pl.sum_horizontal([value for name, value in inverses.items() if name != "revisit"])),
            **{f"{name}_present": pl.col(f"{name}_rank").is_not_null().cast(pl.UInt8) for name in sources},
        )
        .with_columns(source_count=pl.sum_horizontal([f"{name}_present" for name in SOURCES]))
        .sort(["request_id", "priority", "item_id"], descending=[False, True, False])
        .with_columns(pool_rank=pl.col("item_id").cum_count().over("request_id"))
        .filter(pl.col("pool_rank") <= budget)
    )


def add_features(pool, queries, user_history, state_features, counts, co, cutoff):
    keys = queries.lazy().select("request_id", "user_id", "anchor", "anchor_us", *GROUP)
    candidates = pool.lazy().join(keys, on="request_id")
    events = user_history.filter(pl.col("event_type").is_in(["view", "favorite"]))
    pairs = candidates.select(*QUERY_ITEM, "user_id", "anchor_us")
    personal = batch_personal(pairs, events, cutoff)
    anchor_location = (keys.join(events.filter(pl.col("event_type") == "view")
                                 .select("user_id", pl.col("item_id").alias("anchor"),
                                         pl.col(T).alias("anchor_us"), "location_id"),
                                 on=["user_id", "anchor", "anchor_us"])
                       .group_by("request_id").agg(pl.col("location_id").min().alias("anchor_location")))
    group_sizes = state_features.drop_nulls(GROUP).group_by(GROUP).len(name="group_size")
    # The proxy counts inventory known before the earliest anchor. Per-request
    # post-anchor exclusions are applied only in eligibility, outside the model.
    features = (candidates.join(personal, on=QUERY_ITEM, how="left")
                .join(anchor_location, on="request_id", how="left")
                .join(state_features.select("item_id", "location_id"), on="item_id", how="left")
                .join(group_sizes, on=GROUP, how="left")
                .join(counts, on="item_id", how="left")
                .join(co.lazy().select(*QUERY_ITEM, pl.col("support").alias("directional_support"),
                                       "matching_seeds"), on=QUERY_ITEM, how="left")
                .with_columns(
                    pl.col("view_count", "favorite_count", "contacts", "directional_support", "matching_seeds")
                    .fill_null(0),
                    same_location=(pl.col("anchor_location") == pl.col("location_id")).cast(pl.Float32),
                    eligible_group_size=(pl.col("group_size").cast(pl.Int64) - 1).clip(lower_bound=0))
                .with_columns(favorited=pl.col("favorite_count") > 0,
                              repeat_interactions=(pl.col("view_count").cast(pl.Int64) + pl.col("favorite_count") - 1).clip(lower_bound=0),
                              local_contacts_7d=pl.col("contacts")))
    return collect(features.select(*QUERY_ITEM, *[pl.col(name).cast(pl.Float32) for name in FEATURES])
                   .sort(QUERY_ITEM))
