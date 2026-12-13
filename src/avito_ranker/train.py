"""Build Y40 or E2 groups from historical Parquet and fit a separate model."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostRanker

from .features import FEATURES
from .local_popularity import contact_counts
from .pipeline import (
    GRAPH, QueryShard, Retrieval, candidate_batches, check_hashes, check_space, config,
    eligible_targets, feature_matrix, g75, historical_snapshots, local_by_market,
    shared_context,
)
from .retrieval import seeds
from .storage import build_edges, save, source_partitions
from .validation import CONTACT, DAY, LOOKBACK, PAIR, QUERY_ITEM, T, collect, context, pseudo_requests, user_bucket

DAYS = (3, 4, 5)
BUCKET_LIMIT = 400
BUCKET_STEP = 5
PARAMS = dict(loss_function="YetiRank", task_type="CPU", iterations=80, depth=5, learning_rate=.06,
              l2_leaf_reg=5, random_seed=42, thread_count=3, allow_writing_files=False, verbose=False)


def train_cutoff(day):
    if type(day) is not int or day not in DAYS:
        raise ValueError("Training is defined for D3, D4 and D5")
    return -day * DAY


def training_shards(sample, queries, cutoff):
    sample = sample.with_columns(bucket=user_bucket().cast(pl.UInt16))
    queries = queries.with_columns(bucket=user_bucket().cast(pl.UInt16))
    for low in range(0, BUCKET_LIMIT, BUCKET_STEP):
        mask = pl.col("bucket").is_between(low, low + BUCKET_STEP, closed="left")
        selected = queries.filter(mask)
        if selected.height:
            events = sample.filter(mask).drop("bucket").lazy()
            seen, blocked = context(events, selected, cutoff)
            yield QueryShard(selected, events, blocked, seeds(selected, seen, 4))


def labeled_matrix(matrix, queries, targets):
    joined = (matrix.join(targets.with_columns(pl.lit(1, dtype=pl.UInt8).alias("target")),
                          on=QUERY_ITEM, how="left", validate="1:1")
              .with_columns(pl.col("target").fill_null(0)))
    keep = (joined.group_by("request_id").agg(pl.len().alias("n"), pl.col("target").sum().alias("hits"))
            .filter(pl.col("hits").is_between(1, pl.col("n") - 1)).select("request_id"))
    return (joined.join(keep, on="request_id", how="semi")
            .join(queries.select("request_id", "bucket", "user_id"), on="request_id", validate="m:1")
            .sort(["bucket", *QUERY_ITEM]))


def prepare_day(source, day, scratch, component='y40'):
    cutoff = train_cutoff(day)
    freeze = cutoff - LOOKBACK
    source_log = pl.scan_parquet(source)
    history = g75(source_log) if component == "y40" else source_log
    limit = config()[component]["buyer_blocks"][1]
    prefix = history.filter(pl.col(T) < cutoff)
    sample = history.filter(user_bucket() < limit)
    events = collect(sample.filter(pl.col(T) < cutoff))
    all_queries = pseudo_requests(events.lazy(), cutoff)
    blocked = events.filter(pl.col("event_type") == CONTACT).select(PAIR).unique()

    check_space(scratch, 1)
    with TemporaryDirectory(dir=scratch) as tmp:
        state_scan, feature_scan = historical_snapshots(prefix, source, Path(tmp), cutoff)
        state, feature = collect(state_scan).lazy(), collect(feature_scan).lazy()
    targets = eligible_targets(sample, all_queries, cutoff, state, blocked)
    queries = all_queries.join(targets.select("request_id").unique(), on="request_id", how="semi")
    shards = list(training_shards(events, queries, cutoff))
    if not shards:
        raise ValueError(f"No labeled queries for D{day}")
    _, seed_keys = shared_context(shards)
    graph_prefix = prefix.filter(pl.col(T) < freeze)
    check_space(scratch, 1)
    with TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp)
        partitions = source_partitions(graph_prefix, folder, GRAPH)
        edges = build_edges(partitions, folder, graph_prefix, seed_keys, freeze, GRAPH)
    counts = collect(contact_counts(graph_prefix, freeze)).lazy()
    local = local_by_market(queries, blocked, state, counts)
    retrieval = Retrieval(state, feature, counts, local, edges, cutoff)

    paths = []
    for index, (batch, personal, _, candidates, raw_direction) in enumerate(candidate_batches(shards, retrieval)):
        check_space(scratch)
        matrix = feature_matrix(candidates, batch, personal, retrieval, raw_direction)
        selected = labeled_matrix(matrix, batch, targets)
        destination = scratch / f"d{day}-{index:03}.parquet"
        save(selected, destination)
        paths.append(destination)
    return (pl.scan_parquet(paths).select(*FEATURES, "bucket", *QUERY_ITEM, "user_id", "target")
            .sort(["bucket", *QUERY_ITEM]).with_columns(day=pl.lit(day, dtype=pl.Int8)))


@dataclass
class Training:
    features: np.ndarray
    labels: np.ndarray
    sizes: np.ndarray


def training_arrays(frame):
    groups = (frame.group_by("day", "bucket", "request_id", maintain_order=True)
              .agg(pl.len().alias("size"), pl.col("target").sum().alias("hits")))
    counts = groups["size"].to_numpy()
    hits = groups["hits"].to_numpy()
    if (not len(counts) or counts.sum() != frame.height or (counts > 100).any()
            or (hits == 0).any() or (hits >= counts).any()):
        raise ValueError("Invalid ranking groups")
    features = frame.select(FEATURES).to_numpy(order="c")
    if np.isinf(features).any():
        raise ValueError("Infinite training feature")
    return Training(features, frame["target"].to_numpy(), counts)


def train(data, output, component="y40"):
    spec = config()["y40"]
    if (spec["training_days"] != list(DAYS) or spec["buyer_blocks"] != [0, BUCKET_LIMIT]
            or spec["training_background"] != "G75" or spec["params"] != PARAMS):
        raise ValueError("Training settings differ from the Y40 recipe")
    if component not in ("y40", "e2"):
        raise ValueError("Unknown ranker")
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Choose a new output path for the refit")
    output.parent.mkdir(parents=True, exist_ok=True)
    check_hashes(data, {"history.parquet": config()["input_sha256"]["history.parquet"]})
    check_space(output.parent, 2)
    with TemporaryDirectory(prefix="avito-train-", dir=output.parent) as tmp:
        scratch = Path(tmp)
        spec = config()[component]
        frames = [prepare_day(data / "history.parquet", day, scratch, component)
                  for day in spec["training_days"]]
        matrix = pl.concat(frames)
        if component == "e2":
            matrix = matrix.sort(QUERY_ITEM)
        arrays = training_arrays(collect(matrix))
        staging = scratch / output.name
        if component == "y40":
            model = CatBoostRanker(**PARAMS)
            model.fit(arrays.features, arrays.labels,
                      group_id=np.repeat(np.arange(len(arrays.sizes)), arrays.sizes))
            model.save_model(str(staging))
        else:
            model = lgb.LGBMRanker(**spec["params"])
            model.fit(arrays.features, arrays.labels, group=arrays.sizes, feature_name=FEATURES)
            model.booster_.save_model(str(staging))
        with output.open("xb") as destination, staging.open("rb") as source:
            destination.write(source.read())
    return len(arrays.labels), len(arrays.sizes)
