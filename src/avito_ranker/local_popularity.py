"""Rank local listings by the number of first contacts in the prior week."""
import polars as pl

from .validation import CONTACT, DAY, GROUP, T


def contact_counts(history, feature_time):
    return (history.filter(pl.col(T).is_between(feature_time - 7 * DAY, feature_time, closed="left")
                           & (pl.col("event_type") == CONTACT))
            .group_by("item_id").len(name="contacts"))


def local_top(state, limits, counts):
    return (state.select("item_id", *GROUP).join(limits, on=GROUP)
            .join(counts, on="item_id", how="left")
            .with_columns(pl.col("contacts").fill_null(0))
            .sort([*GROUP, "contacts", "item_id"], descending=[False, False, True, False])
            .with_columns(position=pl.col("item_id").cum_count().over(GROUP))
            .filter(pl.col("position") <= pl.col("limit")))
