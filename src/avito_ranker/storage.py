"""Partition large Polars operations on local disk."""
import csv
import filecmp
import hashlib
import json
import os
from pathlib import Path
import tempfile

import polars as pl

from .retrieval import neighbors, transitions
from .validation import CONTACT, GROUP, T, collect

META = [*GROUP, "location_id"]


def cache_dir(root, settings):
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    path = root / key
    path.mkdir(parents=True, exist_ok=True)
    return path


def save(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.write_parquet(temporary)
    temporary.replace(path)


def cached(path, factory):
    if not path.exists():
        save(factory(), path)
    return pl.read_parquet(path)


def fingerprint(path):
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def source_partitions(history, path, args):
    inputs = path / "partitions"
    marker = path / "partitioned"
    if not marker.exists():
        import shutil
        if inputs.exists():
            shutil.rmtree(inputs)
        inputs.mkdir()
        (
            history.filter(pl.col("event_type").is_in(["view", CONTACT]))
            .filter(pl.col("user_id").hash(seed=92) % 100 < args.transition_percent)
            .select("user_id", "item_id", "event_type", T, *GROUP)
            .with_columns(shard=(pl.col("user_id").hash(seed=43) % args.shards).cast(pl.UInt16))
            .sink_parquet(pl.PartitionBy(inputs, key="shard", include_key=False), engine="streaming")
        )
        marker.touch()
    return sorted({file.parent for file in inputs.rglob("*.parquet")})


def build_edges(partitions, path, history, seed_keys, feature_time, args):
    artifact = path / "neighbors.parquet"
    if artifact.exists():
        return pl.read_parquet(artifact)
    parts = []
    for index, partition in enumerate(partitions):
        output = path / f"edges-{index:02}.parquet"
        if not output.exists():
            part = pl.scan_parquet(partition / "*.parquet")
            save(collect(transitions(part, feature_time, seed_keys, args.max_views, args.horizon)), output)
        parts.append(pl.scan_parquet(output))
    return cached(artifact, lambda: neighbors(parts, history, feature_time))


def scan_edges(history, seed_keys, feature_time, args):
    """Compute the same graph without writing raw event partitions."""
    events = history.filter(pl.col("event_type").is_in(["view", CONTACT]))
    by_user = pl.col("user_id").hash(seed=43) % args.shards
    parts = [collect(transitions(events.filter(by_user == index), feature_time, seed_keys,
                                 args.max_views, args.horizon)).lazy()
             for index in range(args.shards)]
    return neighbors(parts, history, feature_time)


def item_partitions(history, cache, source):
    key = {"input": fingerprint(source), "polars": pl.__version__, "item_partitions": 1}
    folder = cache_dir(cache, key)
    marker = folder / "ready"
    if not marker.exists():
        # Build into a fresh directory. Readers only see it once all files are complete.
        temporary = Path(tempfile.mkdtemp(dir=folder))
        (history.select("item_id", T, *META)
         .with_columns(shard=(pl.col("item_id").hash(seed=75) % 32).cast(pl.UInt16))
         .sink_parquet(pl.PartitionBy(temporary, key="shard", include_key=False), engine="streaming"))
        marker.write_text(temporary.name)
    return folder / marker.read_text()


def snapshots(history, cache, source, cutoff, feature_time):
    folder = cache_dir(cache, {"input": fingerprint(source), "polars": pl.__version__,
                              "cutoff": cutoff, "feature_time": feature_time, "snapshot": 1})
    outputs = []
    for index, group in enumerate(sorted(item_partitions(history, cache, source).glob("shard=*"))):
        output = folder / f"{index:02}.parquet"
        if not output.exists():
            result = collect(
                pl.scan_parquet(group / "*.parquet").filter(pl.col(T) < cutoff)
                .sort(["item_id", T, *META], nulls_last=True).group_by("item_id")
                .agg(pl.struct(META).last().alias("cutoff_meta"),
                     pl.struct(META).filter(pl.col(T) < feature_time).last().alias("feature_meta"))
            )
            save(result, output)
        outputs.append(output)
    if not outputs:
        raise RuntimeError("Missing item partitions")
    state = pl.scan_parquet(outputs)
    return (state.select("item_id", pl.col("cutoff_meta").struct.unnest()),
            state.filter(pl.col("feature_meta").is_not_null())
            .select("item_id", pl.col("feature_meta").struct.unnest()))


def scan_snapshots(history, cutoff, feature_time, *, need_current):
    """Read item shards on demand to keep the raw snapshot out of scratch storage."""
    items = history.filter(pl.col(T) < (cutoff if need_current else feature_time)).select("item_id", T, *META)
    by_item = pl.col("item_id").hash(seed=75) % 32
    current, prior = [], []
    for index in range(32):
        ordered = items.filter(by_item == index).sort(["item_id", T, *META], nulls_last=True)
        aggregate = pl.struct(META).filter(pl.col(T) < feature_time).last().alias("feature_meta")
        if need_current:
            part = collect(ordered.group_by("item_id").agg(pl.struct(META).last().alias("cutoff_meta"), aggregate))
            current.append(part.select("item_id", pl.col("cutoff_meta").struct.unnest()))
        else:
            part = collect(ordered.group_by("item_id").agg(aggregate))
        prior.append(part.filter(pl.col("feature_meta").is_not_null())
                     .select("item_id", pl.col("feature_meta").struct.unnest()))
    return pl.concat(current, rechunk=False).lazy() if need_current else None, pl.concat(prior, rechunk=False).lazy()


def write_csv(destination, rows):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=destination.parent,
                                     delete=False) as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["request_id", "item_ids"])
        writer.writerows((request, " ".join(map(str, items or []))) for request, items in rows)
    temporary = Path(file.name)
    try:
        os.link(temporary, destination)
    except FileExistsError:
        if not filecmp.cmp(temporary, destination, shallow=False):
            raise FileExistsError(f"Use a different output path to preserve {destination}") from None
    finally:
        temporary.unlink()
