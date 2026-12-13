"""Shared batch inference and open temporal evaluation."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostRanker

from .features import FEATURES, add_features, batch_revisit, pool
from .local_popularity import contact_counts, local_top
from .retrieval import directional, ranked, seeds
from .storage import build_edges, save, scan_edges, scan_snapshots, snapshots, source_partitions, write_csv
from .validation import (
    DAY, DISCOUNT, GROUP, IDEAL, LOOKBACK, QUERY_ITEM, T, collect, context,
    eligible, pseudo_requests, target_contacts, user_bucket,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
FUSION = dict(method="weighted_rrf", top_k=10, offset=2, y40=7, e2=3)
SHARDS = 32
BATCH_SIZE = 8000
OPEN_CUTOFF = -2 * DAY
OPEN_BUCKETS = (750, 790)
GRAPH = SimpleNamespace(shards=SHARDS, max_views=20, horizon=6, transition_percent=100)
GIB = 2**30


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def config():
    return json.loads((ROOT / "models/ensemble.json").read_text(encoding="utf-8"))


def check_hashes(folder, expected):
    for name, sha256 in expected.items():
        if digest(folder / name) != sha256:
            raise ValueError(f"SHA-256 mismatch: {name}")


@dataclass
class Ensemble:
    y40: CatBoostRanker
    e2: lgb.Booster


def load_model():
    spec = config()
    if spec["features"] != FEATURES or spec["fusion"] != FUSION:
        raise ValueError("Unexpected feature schema or fusion settings")
    check_hashes(MODEL_DIR, spec["models"])
    y40 = CatBoostRanker().load_model(str(MODEL_DIR / "y40.cbm"))
    e2 = lgb.Booster(model_file=str(MODEL_DIR / "e2.txt"))
    if y40.tree_count_ != 80 or y40.feature_names_ != [str(i) for i in range(len(FEATURES))]:
        raise ValueError("Unexpected CatBoost tree count or feature order")
    if e2.num_trees() != 101 or e2.feature_name() != FEATURES:
        raise ValueError("Unexpected LightGBM tree count or feature order")
    return Ensemble(y40, e2)


def check_space(path, scratch_gib=0):
    if shutil.disk_usage(path).free < (4 + scratch_gib) * GIB:
        raise RuntimeError("Insufficient disk space for the 4 GiB free-space reserve")


def g75(history):
    return history.filter(~user_bucket().is_between(450, 700, closed="left"))


def historical_snapshots(prefix, source, scratch, cutoff):
    return snapshots(prefix, scratch, source, cutoff, cutoff - LOOKBACK)


def production_inputs(data):
    check_hashes(data, config()["input_sha256"])
    main, extra = (pl.scan_parquet(data / name) for name in ("requests.parquet", "requests_extra.parquet"))
    for table, size in ((main, 31038), (extra, 539098)):
        stats = collect(table.select(
            pl.len().alias("rows"), pl.col("request_id").n_unique().alias("unique"),
            pl.col("anchor_view_offset_us").min().alias("first"),
            pl.col("anchor_view_offset_us").max().alias("last"),
        )).row(0)
        if stats[:3] != (size, size, -LOOKBACK) or stats[3] >= 0:
            raise ValueError("Unexpected production requests or anchor window")
    if collect(main.join(extra, on=main.collect_schema().names(), how="semi").select(pl.len())).item() != 31038:
        raise ValueError("Main and extra requests do not match")
    catalog = collect(pl.scan_parquet(data / "catalog.parquet").select("item_id", *GROUP)).lazy()
    queries = collect(extra.with_row_index("output_row")
                      .rename({"anchor_item_id": "anchor", "anchor_view_offset_us": "anchor_us"})
                      .join(catalog.select(pl.col("item_id").alias("anchor"), *GROUP),
                            on="anchor", how="left"))
    if queries.height != 539098:
        raise ValueError("Catalog join did not preserve the requests")
    return collect(main.select("request_id")), queries, catalog


@dataclass
class QueryShard:
    queries: pl.DataFrame
    sample: pl.LazyFrame
    blocked: pl.DataFrame
    seeds: pl.DataFrame


def query_shards(queries, prefix, cutoff, folder):
    """Keep all requests and personal history for each buyer in one shard."""
    key = (pl.col("user_id").hash(seed=43) % SHARDS).cast(pl.UInt16).alias("shard")
    materialize = shutil.disk_usage(folder.parent).free >= 5.5 * GIB
    if materialize:
        folder.mkdir()
        (prefix.join(queries.lazy().select("user_id").unique(), on="user_id", how="semi")
         .with_columns(key).sink_parquet(pl.PartitionBy(folder, key="shard", include_key=False),
                                        engine="streaming"))
    shards = []
    for (index,), part in sorted(queries.with_columns(key).partition_by("shard", as_dict=True).items()):
        if materialize:
            files = sorted((folder / f"shard={index}").glob("*.parquet"))
            sample = pl.scan_parquet(files) if files else prefix.limit(0)
        else:
            sample = (prefix.filter(key == index)
                      .join(part.lazy().select("user_id").unique(), on="user_id", how="semi"))
        seen, blocked = context(collect(sample).lazy(), part, cutoff)
        shards.append(QueryShard(part, sample, blocked, seeds(part, seen, 4)))
    return shards


@dataclass
class Retrieval:
    state: pl.LazyFrame
    feature_state: pl.LazyFrame
    counts: pl.LazyFrame
    local: pl.LazyFrame
    edges: pl.DataFrame
    cutoff: int


def shared_retrieval(queries, blocked, seed_keys, prefix, source, cutoff, scratch, *, catalog=None):
    """Build the graph and demand only from events strictly before F."""
    freeze = cutoff - LOOKBACK
    check_space(scratch, .1)
    background = prefix.filter(pl.col(T) < freeze)
    if shutil.disk_usage(scratch).free >= 6 * GIB:
        with TemporaryDirectory(dir=scratch) as tmp:
            folder = Path(tmp)
            parts = source_partitions(background, folder, GRAPH)
            edges = build_edges(parts, folder, background, seed_keys, freeze, GRAPH)
    else:
        edges = scan_edges(background, seed_keys, freeze, GRAPH)
    counts = collect(contact_counts(background, freeze)).lazy()
    check_space(scratch, .1)
    if shutil.disk_usage(scratch).free >= 6 * GIB:
        with TemporaryDirectory(dir=scratch) as tmp:
            state, feature = historical_snapshots(prefix, source, Path(tmp), cutoff)
            state = collect(state).lazy() if catalog is None else catalog
            feature = collect(feature).lazy()
    else:
        state, feature = scan_snapshots(prefix, cutoff, freeze, need_current=catalog is None)
        if catalog is not None:
            state = catalog
    local = local_by_market(queries, blocked, state, counts)
    return Retrieval(state, feature, counts, local, edges, cutoff)


def local_by_market(queries, blocked, state, counts):
    excluded = blocked.lazy().group_by("user_id").len(name="blocked")
    limits = (queries.lazy().select("user_id", *GROUP).unique().join(excluded, on="user_id", how="left")
              .group_by(GROUP).agg((pl.col("blocked").fill_null(0).max() + 101).alias("limit")))
    return collect(local_top(state, limits, counts)).lazy()


def candidate_batches(shards, retrieval, batch_size=BATCH_SIZE):
    """Return the fused candidate pool and directional edge features per batch."""
    for shard in shards:
        sample = collect(shard.sample).lazy()
        co = directional(shard.seeds, retrieval.edges).lazy()
        for offset in range(0, shard.queries.height, batch_size):
            queries = shard.queries.slice(offset, batch_size)
            raw_direction = collect(co.join(queries.lazy().select("request_id"), on="request_id", how="semi"))
            yield queries, sample, shard.blocked, candidate_pool(
                queries, sample, shard.blocked, raw_direction, retrieval
            ), raw_direction


def candidate_pool(queries, sample, blocked, direction, retrieval):
    def allowed(pairs):
        return eligible(pairs, queries, retrieval.state, blocked)

    revisit = batch_revisit(queries, sample, retrieval.cutoff, retrieval.state, blocked)
    directed = ranked(allowed(direction.lazy()), "directional", ["score", "support"])
    demand = (queries.lazy().select("request_id", *GROUP).join(retrieval.local, on=GROUP)
              .select(*QUERY_ITEM, pl.col("contacts").cast(pl.Float64).alias("score")))
    popular = ranked(allowed(demand), "local", ["score"])
    return pool(dict(revisit=revisit, directional=directed, local=popular), 100)


def feature_matrix(candidates, queries, sample, retrieval, direction):
    frame = add_features(candidates, queries, sample, retrieval.feature_state,
                         retrieval.counts, direction, retrieval.cutoff)
    if frame.columns != QUERY_ITEM + FEATURES or not frame.select(QUERY_ITEM).equals(
            candidates.select(QUERY_ITEM).sort(QUERY_ITEM)):
        raise ValueError("Features did not preserve the candidate pool and schema")
    return frame


def fuse_ranks(frame):
    # 27720 is divisible by every denominator from 3 to 12.
    def points(column):
        rank = pl.col(column).cast(pl.Int64)
        return pl.when(rank <= 10).then(27720 // (2 + rank)).otherwise(0)

    score = FUSION["y40"] * points("rank_y40") + FUSION["e2"] * points("rank_e2")
    order = ranked(frame.lazy().with_columns(score=score), "ensemble", ["score"])
    return order.select(*QUERY_ITEM, "rank")


def rank_candidates(model, matrix):
    if not matrix.height:
        return matrix.select(QUERY_ITEM).with_columns(pl.lit(None, dtype=pl.UInt32).alias("rank"))
    x = matrix.select(FEATURES).to_numpy(order="c")
    y40 = model.y40.predict(x, ntree_end=80, thread_count=3)
    e2 = model.e2.predict(x, num_iteration=101, num_threads=2)
    if not np.isfinite(y40).all() or not np.isfinite(e2).all():
        raise ValueError("Non-finite model scores")
    rows = matrix.select(QUERY_ITEM).with_columns(pl.Series("y40", y40), pl.Series("e2", e2))
    for name in ("y40", "e2"):
        rows = (rows.sort(["request_id", name, "item_id"], descending=[False, True, False])
                .with_columns(pl.col("item_id").cum_count().over("request_id").alias("rank_" + name)))
    return fuse_ranks(rows)


def score_batches(model, batches, retrieval):
    for queries, sample, blocked, candidates, direction in batches:
        features = feature_matrix(candidates, queries, sample, retrieval, direction)
        yield queries, blocked, rank_candidates(model, features)


def store_rankings(scored, state, scratch, *, for_export):
    paths = []
    for index, (queries, blocked, ranking) in enumerate(scored):
        check_space(scratch)
        if for_export:
            selected = ranking.filter(pl.col("rank") <= 10)
            pairs = selected.select(QUERY_ITEM)
            if pairs.is_duplicated().any() or collect(
                    eligible(pairs.lazy(), queries, state, blocked)).height != pairs.height:
                raise ValueError("Invalid production recommendation")
            grouped = selected.group_by("request_id").agg(pl.col("item_id").sort_by("rank"))
            ranking = queries.select("request_id", "output_row").join(grouped, on="request_id", how="left")
        path = scratch / f"ranks-{index:04}.parquet"
        save(ranking, path)
        paths.append(path)
    return pl.scan_parquet(paths)


def export_csv(main, predictions, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = collect(predictions.sort("output_row").select("request_id", "item_id"))
    if rows.height != 539098 or rows["request_id"].n_unique() != rows.height:
        raise ValueError("Missing or duplicate extra requests")
    write_csv(output / "answer_extra.csv", rows.iter_rows())
    primary = main.join(rows, on="request_id", how="inner", maintain_order="left", validate="1:1")
    if primary.height != 31038:
        raise ValueError("Missing main requests")
    write_csv(output / "answer.csv", primary.iter_rows())
    if (output / "answer.csv").stat().st_size > 5_000_000:
        raise ValueError("Main CSV exceeds 5 MB")
    check_hashes(output, config()["output_sha256"])
    return primary.height, rows.height


def prepare_predict(data, scratch):
    main, queries, catalog = production_inputs(data)
    source = data / "history.parquet"
    prefix = pl.scan_parquet(source).filter(pl.col(T) < 0)
    shards = query_shards(queries, prefix, 0, scratch / "users")
    blocked, keys = shared_context(shards)
    retrieval = shared_retrieval(queries, blocked, keys, prefix, source, 0, scratch, catalog=catalog)
    return main, queries, shards, retrieval


def shared_context(shards):
    blocked = pl.concat([shard.blocked for shard in shards])
    keys = pl.concat([shard.seeds for shard in shards]).select(*GROUP, "source_item").unique()
    return blocked, keys


def prepare_evaluate(data, scratch):
    source = data / "history.parquet"
    history = g75(pl.scan_parquet(source))
    cutoff = OPEN_CUTOFF
    first, last = OPEN_BUCKETS
    if config()["buyer_blocks"][1] > first or -min(config()["training_days"]) * DAY + DAY > cutoff:
        raise ValueError("Open evaluation overlaps the training groups or target window")
    background = history.filter(pl.col(T) < cutoff)
    cohort = user_bucket().is_between(first, last, closed="left")
    prefix = background.filter(cohort)
    queries = pseudo_requests(prefix, cutoff)
    shards = query_shards(queries, prefix, cutoff, scratch / "users")
    blocked, keys = shared_context(shards)
    retrieval = shared_retrieval(queries, blocked, keys, background, source, cutoff, scratch)
    return queries, shards, retrieval, history.filter(cohort), blocked


def eligible_targets(history, queries, cutoff, state, blocked):
    contacts = target_contacts(history, queries, cutoff)
    return collect(eligible(contacts.lazy(), queries, state, blocked))


def evaluate_metrics(targets, predictions, n_queries):
    """The full target list supplies the denominators, including retrieval misses."""
    if targets.select(QUERY_ITEM).is_duplicated().any():
        raise ValueError("Duplicate target")
    if not targets.height:
        raise ValueError("No valid targets")
    predictions = collect(predictions.select(*QUERY_ITEM, "rank"))
    ranks = predictions["rank"]
    if not ranks.dtype.is_integer() or ranks.null_count() or not ranks.is_between(1, 100).all():
        raise ValueError("Prediction ranks must be non-null integers in [1, 100]")
    groups = predictions.group_by("request_id").agg(
        size=pl.len(), items=pl.col("item_id").n_unique(),
        positions=pl.col("rank").n_unique(), last=pl.col("rank").max(),
    )
    if groups.filter(pl.col("items") != pl.col("size")).height:
        raise ValueError("Duplicate item_id within a prediction request")
    if groups.filter(pl.col("positions") != pl.col("size")).height:
        raise ValueError("Duplicate rank within a prediction request")
    if groups.filter(pl.col("last") != pl.col("size")).height:
        raise ValueError("Prediction ranks must be consecutive from 1 within each request")

    joined = collect(targets.lazy().join(predictions.lazy(), on=QUERY_ITEM, how="left", validate="1:1")
                     .sort(QUERY_ITEM))
    ranks = joined["rank"].fill_null(101).to_numpy()
    discounts = np.r_[0., DISCOUNT, np.zeros(91)]
    groups = joined["request_id"].rle_id().to_numpy()
    sizes = np.bincount(groups)
    gains = np.bincount(groups, weights=discounts[ranks])
    hits = np.bincount(groups, weights=ranks <= 100)
    return dict(requests=n_queries, requests_with_targets=len(sizes),
                ndcg_10=float(np.mean(gains / np.asarray(IDEAL)[np.minimum(sizes, 10)])),
                recall_100=float(np.mean(hits / sizes)))
