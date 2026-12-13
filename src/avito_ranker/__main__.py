"""Train, evaluate, predict, or verify the Y40 and E2 ensemble."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("POLARS_MAX_THREADS", "2")

from .pipeline import (
    candidate_batches, check_hashes, check_space, config, eligible_targets, evaluate_metrics,
    export_csv, load_model, prepare_evaluate, prepare_predict, score_batches, store_rankings,
)
from .verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("predict", "evaluate", "verify", "train"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("output"))
    parser.add_argument("--component", choices=("y40", "e2"), default="y40")
    args = parser.parse_args()

    if args.command == "train":
        from .train import train
        name = "y40-refit.cbm" if args.component == "y40" else "e2-refit.txt"
        rows, groups = train(args.data, args.out / name, args.component)
        print(f"Training rows: {rows}\nTraining groups: {groups}")
        return
    if args.command == "verify":
        check_hashes(args.data, config()["input_sha256"])
        check_hashes(args.out, config()["output_sha256"])
        result = verify(args.data, args.out)
        print(f"Identical shared rankings: {result['identical_shared_requests']}")
        return

    model = load_model()
    check_space(Path.cwd(), .2)
    with TemporaryDirectory(prefix="avito-", dir=Path.cwd()) as folder:
        scratch = Path(folder)
        if args.command == "predict":
            main_queries, _, shards, retrieval = prepare_predict(args.data, scratch)
        else:
            queries, shards, retrieval, cohort, blocked = prepare_evaluate(args.data, scratch)
        batches = candidate_batches(shards, retrieval)
        scores = score_batches(model, batches, retrieval)
        prediction = store_rankings(scores, retrieval.state, scratch, for_export=args.command == "predict")
        if args.command == "predict":
            main_count, extra_count = export_csv(main_queries, prediction, args.out)
            print(f"answer.csv: {main_count} requests\nanswer_extra.csv: {extra_count} requests")
        else:
            labels = eligible_targets(cohort, queries, retrieval.cutoff, retrieval.state, blocked)
            metrics = evaluate_metrics(labels, prediction, queries.height)
            print(f"Requests: {metrics['requests']}\nRequests with targets: {metrics['requests_with_targets']}")
            print(f"NDCG@10: {metrics['ndcg_10']:.5f}\nRecall@100: {metrics['recall_100']:.5f}")


if __name__ == "__main__":
    main()
