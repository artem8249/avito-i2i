"""Sparse directional transitions and fixed-budget candidate retrieval."""
import polars as pl

from .validation import CONTACT, DAY, GROUP, HOUR, QUERY_ITEM, T, collect

USER_GROUP = ["user_id", *GROUP]


def seeds(queries, seen, recent):
    anchor = queries.select("request_id", pl.col("anchor").alias("source_item"), *GROUP).with_columns(
        pl.lit(1.0).alias("seed_weight"))
    recent_items = (seen.lazy().sort(["request_id", "last_seen", "item_id"], descending=[False, True, False])
                    .with_columns(position=pl.col("item_id").cum_count().over("request_id"))
                    .filter(pl.col("position") <= recent)
                    .join(queries.lazy().select("request_id", *GROUP), on="request_id")
                    .with_columns(seed_weight=0.7 / pl.col("position").sqrt())
                    .select("request_id", pl.col("item_id").alias("source_item"), *GROUP, "seed_weight"))
    return pl.concat([anchor, collect(recent_items)])


def transitions(events, feature_time, seed_keys, max_views, horizon_hours):
    """Emit at most max_views pairs per contact, then retain one vote per buyer and edge."""
    time_limit = horizon_hours * HOUR
    ordered = (
        events.filter(pl.col(T) < feature_time).drop_nulls(GROUP)
        .unique(subset=[*USER_GROUP, T, "event_type", "item_id"])
        .with_columns(is_view=pl.col("event_type") == "view")
        # Contacts sort first at equal timestamps so tied views cannot use the K slots.
        .sort([*USER_GROUP, T, "is_view", "item_id"])
        .with_columns(view_index=pl.col("is_view").cast(pl.Int64).cum_sum().over(USER_GROUP))
    )
    views = (ordered.filter(pl.col("is_view"))
             .select(*USER_GROUP, "view_index", pl.col("item_id").alias("source_item"),
                     pl.col(T).alias("view_us"))
             .join(seed_keys.lazy(), on=[*GROUP, "source_item"], how="semi"))
    messages = (
        ordered.filter(~pl.col("is_view") & (pl.col("view_index") > 0))
        .select(*USER_GROUP, "item_id", T,
                pl.int_ranges((pl.col("view_index") - max_views + 1).clip(lower_bound=1),
                              pl.col("view_index") + 1).alias("view_index"))
        .explode("view_index")
    )
    pair_keys = [*GROUP, "source_item", "item_id"]
    return (
        messages.join(views, on=[*USER_GROUP, "view_index"])
        .filter((pl.col("source_item") != pl.col("item_id"))
                & ((pl.col(T) - pl.col("view_us")) > 0)
                & ((pl.col(T) - pl.col("view_us")) <= time_limit))
        .with_columns(weight=(
            -0.6931471805599453 * ((feature_time - pl.col(T)) / (7 * DAY)
                                  + (pl.col(T) - pl.col("view_us")) / (2 * HOUR))
        ).exp())
        .group_by(*pair_keys, "user_id").agg(pl.col("weight").max())
        .group_by(pair_keys).agg(pl.col("weight").sum(), pl.len().alias("support"))
    )


def neighbors(parts, history, feature_time, limit=100):
    pair_keys = [*GROUP, "source_item", "item_id"]
    edges = collect(pl.concat(parts).group_by(pair_keys).agg(
        pl.col("support").sum(), pl.col("weight").sum()))
    popularity = (history.filter((pl.col(T) < feature_time) & (pl.col("event_type") == CONTACT))
                  .join(edges.lazy().select("item_id").unique(), on="item_id", how="semi")
                  .group_by("item_id").len(name="contacts"))
    return collect(
        edges.lazy().join(popularity, on="item_id", how="left")
        .with_columns(score=pl.col("weight") / (1 + pl.col("contacts").fill_null(0)).pow(0.35))
        .sort([*GROUP, "source_item", "score", "support", "item_id"],
              descending=[False, False, False, True, True, False])
        .with_columns(neighbor_rank=pl.col("item_id").cum_count().over([*GROUP, "source_item"]))
        .filter(pl.col("neighbor_rank") <= limit)
    )


def directional(seeds_frame, edge_frame):
    return collect(
        seeds_frame.lazy().join(edge_frame.lazy(), on=[*GROUP, "source_item"])
        .with_columns(score=pl.col("score") * pl.col("seed_weight"))
        .group_by(QUERY_ITEM).agg(pl.col("score").max(), pl.col("support").max(),
                                pl.col("source_item").n_unique().alias("matching_seeds"))
    )


def ranked(query, source, order, budget=100):
    return collect(
        query.sort(["request_id", *order, "item_id"],
                   descending=[False, *[True] * len(order), False])
        .with_columns(rank=pl.col("item_id").cum_count().over("request_id"),
                      source=pl.lit(source))
        .filter(pl.col("rank") <= budget)
    )
