"""Train the temporal Transformer on a GPU (see src/avalanche/deep.py).

Runs as the "Train deep model (GPU job)" launcher, whose arguments are these flags, or by hand:

    python src/train_gpu.py                                   # 30 epochs of the default model
    python src/train_gpu.py --time-budget-h 6                 # train for 6 hours
    python src/train_gpu.py --time-budget-h 6 --ensemble 3 --d-model 512 --layers 8 --window 28
    python src/train_gpu.py --synthetic --max-rows 20000 --epochs 2   # offline smoke test

Run with --help for all flags. Each flag can also be set by the upper-case environment variable of the
same name (TIME_BUDGET_H, D_MODEL, ...); flags win.
Results are written to <work dir>/gpu-runs/<run id>/ and then copied to <output dir>/gpu-runs/<run id>/;
the job then waits for cloud-storage uploads to finish (longer for more data). Checkpoints stay in the
job's work directory (<work dir>/checkpoints/<run name>/), from which a restarted job resumes.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from avalanche.runtime import limit_threads  # noqa: E402

limit_threads(log=lambda m: print(m, flush=True))

from avalanche import data as D  # noqa: E402
from avalanche import deep  # noqa: E402
from avalanche import model as M  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR"))
    p.add_argument("--checkpoint-dir", default=os.environ.get("CHECKPOINT_DIR"))
    p.add_argument("--run-name", default=None, help="name of the checkpoint folder (default: the job's submission ID)")
    p.add_argument("--synthetic", action="store_true", help="use generated data (offline testing)")
    deep.add_config_arguments(p)
    a = p.parse_args(argv)
    log = lambda m: print(m, flush=True)  # noqa: E731

    cfg = deep.config_from_args(a)
    log(f"== Temporal Transformer for the avalanche danger level  (data: {D.DOI_URL})\nConfig: {cfg}")

    if a.synthetic:
        tmp = Path("/tmp/synthetic_rf1.csv")
        D.make_synthetic().to_csv(tmp, index=False)
        df, schema = D.load(tmp)
        tidy = None
    else:
        files = D.find_data_files()
        df, schema = D.load(files["forecast"])
        tidy = D.load(files["tidy"])[0] if files["tidy"] else None

    output_dir = M.resolve(a.output_dir) if a.output_dir else M.default_output_dir()
    run_name = a.run_name or os.environ.get("RUN_NAME") or os.environ.get("RENKU_SUBMISSION_ID") or "local"
    ckpt_dir = M.resolve(a.checkpoint_dir or "checkpoints") / run_name
    log(f"Output: {output_dir}/gpu-runs/   Checkpoints: {ckpt_dir}")
    metrics = deep.run(df, schema, cfg, output_dir, ckpt_dir, tidy=tidy, log=log)
    M.wait_for_upload(output_dir, log=log, nbytes=metrics.pop("_bytes_copied", 0))
    log(f"== Done: {sum(metrics['train_minutes']):.1f} min of training, test accuracy {metrics['test']['accuracy']:.3f}")


if __name__ == "__main__":
    main()
