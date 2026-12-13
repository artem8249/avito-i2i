"""Independent validation of production CSV files."""
import csv
from hashlib import file_digest
import re
from time import perf_counter

import polars as pl

from .validation import CONTACT, GROUP, LOOKBACK, T, collect

ITEM_TOKEN = re.compile(r"-?(?:0|[1-9][0-9]*)")


def verify_csv(path, requests):
    user_ids = []
    anchors = []
    items = []
    answers = []
    lengths = []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader) != ["request_id", "item_ids"]:
            raise ValueError(f"Invalid header in {path.name}")
        for request, row in zip(requests.iter_rows(), reader, strict=True):
            request_id, user, anchor, _ = request
            if len(row) != 2 or row[0] != request_id:
                raise ValueError(f"Invalid query order or columns in {path.name} at CSV row {reader.line_num}")
            tokens = row[1].split(" ") if row[1] else []
            if len(tokens) > 10 or any(not ITEM_TOKEN.fullmatch(token) for token in tokens):
                raise ValueError(f"Invalid length or item syntax in {path.name} at CSV row {reader.line_num}")
            parsed = [int(token) for token in tokens]
            if len(set(parsed)) != len(parsed) or anchor in parsed:
                raise ValueError(f"Duplicate item or anchor in {path.name} at CSV row {reader.line_num}")
            answers.append(row[1])
            lengths.append(len(parsed))
            user_ids.extend([user] * len(parsed))
            anchors.extend([anchor] * len(parsed))
            items.extend(parsed)
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
        stream.seek(-1, 2)
        if stream.read(1) != b"\n":
            raise ValueError(f"Missing trailing newline in {path.name}")
    pairs = pl.DataFrame({"user_id": user_ids, "anchor_item_id": anchors, "item_id": items})
    answer_frame = requests.with_columns(answer=pl.Series(answers), length=pl.Series(lengths))
    return pairs, answer_frame, dict(rows=requests.height, bytes=path.stat().st_size, sha256=digest,
                                     recommendations=pairs.height, short=sum(length < 10 for length in lengths))


def verify(data, output, expected_rows=(31038, 539098)):
    started = perf_counter()
    catalog = pl.scan_parquet(data/"catalog.parquet").select("item_id", *GROUP)
    history = pl.scan_parquet(data/"history.parquet")
    past_contacts = history.filter((pl.col(T) < 0) & (pl.col("event_type") == CONTACT))
    market_anchor = catalog.rename({"item_id": "anchor_item_id"})
    files = (("answer.csv", "requests.parquet"), ("answer_extra.csv", "requests_extra.parquet"))
    reports = {}
    answers = {}
    earliest = {}
    for expected, (filename, input_name) in zip(expected_rows, files, strict=True):
        requests = pl.read_parquet(data/input_name).select("request_id", "user_id", "anchor_item_id",
                                                           "anchor_view_offset_us")
        if requests.height != expected or requests["request_id"].n_unique() != requests.height:
            raise ValueError(f"Unexpected count or duplicate requests in {input_name}")
        earliest[input_name] = requests["anchor_view_offset_us"].min()
        if earliest[input_name] < -LOOKBACK or requests["anchor_view_offset_us"].max() >= 0:
            raise ValueError(f"C=0 or F=C-6h does not cover anchors in {input_name}")
        pairs, answers[filename], reports[filename] = verify_csv(output/filename, requests)
        frame = pairs.lazy()
        market_eligible = frame.join(market_anchor, on="anchor_item_id").join(catalog, on=["item_id", *GROUP], how="semi")
        if collect(market_eligible.select(pl.len())).item() != pairs.height:
            raise ValueError(f"Inactive candidate or market mismatch in {filename}")
        if collect(frame.join(past_contacts.select("user_id", "item_id"), on=["user_id", "item_id"],
                              how="semi").select(pl.len())).item():
            raise ValueError(f"Previously contacted item in {filename}")
        short = answers[filename].lazy().filter(pl.col("length") < 10).join(market_anchor, on="anchor_item_id")
        market_size = catalog.group_by(GROUP).len(name="inventory")
        contacts = (past_contacts.select("user_id", "item_id").unique()
                    .join(short.select("user_id").unique(), on="user_id", how="semi")
                    .join(catalog, on="item_id"))
        exclusions = (short.select("request_id", "user_id", "anchor_item_id", *GROUP)
                      .join(contacts, on=["user_id", *GROUP])
                      .filter(pl.col("item_id") != pl.col("anchor_item_id"))
                      .group_by("request_id").len(name="excluded"))
        leftovers = collect(short.join(market_size, on=GROUP).join(exclusions, on="request_id", how="left")
                            .with_columns(remaining=pl.col("inventory").cast(pl.Int64)-1-pl.col("excluded").fill_null(0))
                            .select("remaining", "length"))
        if leftovers.height != reports[filename]["short"] or leftovers.filter(pl.col("remaining") != pl.col("length")).height:
            raise ValueError(f"Short list requested in {filename} despite other eligible items")
    if reports["answer.csv"]["bytes"] > 5_000_000:
        raise ValueError("Primary file exceeds 5 MB")
    main, extra = answers["answer.csv"], answers["answer_extra.csv"]
    matched = main.join(extra, on=main.columns, how="semi")
    if matched.height != main.height:
        raise ValueError("Shared queries or ordered results differ")
    return dict(outputs=reports, identical_shared_requests=matched.height, feature_time_us=-LOOKBACK,
                earliest_anchor_us=earliest, seconds=perf_counter()-started)
