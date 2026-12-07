"""Train the avalanche danger level classifier.

Runs as a Renku job (see the "Train model" launcher) or interactively:

    python src/train.py                       # writes to $OUTPUT_DIR or ./outputs
    python src/train.py --output-dir /path    # e.g. a writable data connector
    python src/train.py --inspect             # only print the detected schema

All options can also be set by environment variables, which is how the job launcher
configures them: OUTPUT_DIR, DATA_DIR, TEST_SEASONS, MODELS, N_TREES, MAX_ROWS.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Must run before numpy/scikit-learn are imported (they start their thread pools on import).
from avalanche.runtime import limit_threads  # noqa: E402

N_THREADS = limit_threads(log=lambda m: print(m, flush=True))

from avalanche import data as D  # noqa: E402
from avalanche import model as M  # noqa: E402


def _list(value):
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR"), help="where to write the run (default: ./outputs)")
    p.add_argument("--test-seasons", default=os.environ.get("TEST_SEASONS", "2018-19,2019-20"),
                   help="comma-separated winters held out for testing")
    p.add_argument("--models", default=os.environ.get("MODELS", "random_forest,gradient_boosting"))
    p.add_argument("--n-trees", type=int, default=int(os.environ.get("N_TREES", 150)))
    p.add_argument("--max-rows", type=int, default=int(os.environ.get("MAX_ROWS", 0)) or None)
    p.add_argument("--synthetic", action="store_true", help="use generated data (offline testing)")
    p.add_argument("--inspect", action="store_true", help="print the dataset schema and exit")
    a = p.parse_args(argv)

    print(f"== Avalanche danger level training  (data: {D.DOI_URL})", flush=True)
    if a.synthetic:
        raw = D.make_synthetic()
        tmp = Path("/tmp/synthetic_rf1.csv")
        raw.to_csv(tmp, index=False)
        df, schema = D.load(tmp)
        tidy = None
    else:
        df = schema = tidy = None

    if a.inspect:
        if df is None:
            files = D.find_data_files()
            print({k: str(v) for k, v in files.items()})
            for which, path in files.items():
                if path:
                    d, s = D.load(path, which)
                    print(f"\n--- {which} ---\n{D.describe(d, s)}")
                    print(d.head(3).T.to_string())
        else:
            print(D.describe(df, schema))
        return

    metrics = M.train(
        output_dir=a.output_dir, test_seasons=_list(a.test_seasons), models=_list(a.models),
        n_trees=a.n_trees, max_rows=a.max_rows, df=df, schema=schema, tidy=tidy, n_jobs=N_THREADS,
        log=lambda m: print(m, flush=True),
    )
    best = metrics["models"][metrics["best_model"]]
    print(f"== Done in {metrics['total_seconds']}s. Best: {metrics['best_model']} "
          f"accuracy={best['test']['accuracy']:.3f} macro-F1={best['test']['macro_f1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
