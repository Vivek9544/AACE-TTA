"""
Runs a list of experiment configs back-to-back, unattended, each in its own
`python scripts/run_tta.py <config>` process (so one failure cannot affect the
next run, and GPU memory is fully released between runs).

A config whose output CSV in results/ already exists is SKIPPED, so an interrupted
queue can simply be started again; pass --force to rerun everything.
Wildcards are expanded here (PowerShell does not expand them for Python).

Usage:  python scripts\\run_queue.py configs\\tune\\*.yaml
        python scripts\\run_queue.py configs\\tune\\*.yaml --max-batches 5   (smoke test, saves nothing)
Watch:  Get-Content logs\\queue.log -Wait
"""
import argparse
import csv
import glob
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                                   # project root, so "src" imports
from src.utils.paths import result_csv_path

parser = argparse.ArgumentParser(description="Run several TTA configs one after another.")
parser.add_argument("configs", nargs="+", help="config files or wildcard patterns")
parser.add_argument("--force", action="store_true", help="rerun even if the results CSV already exists")
parser.add_argument("--max-batches", type=int, default=0, metavar="N",
                    help="pass --max-batches N to every run (smoke test; nothing is saved)")
args = parser.parse_args()

configs = sorted({Path(p) for pattern in args.configs for p in glob.glob(pattern)})
if not configs:
    sys.exit(f"no config files match {args.configs}")

queue_log = open(ROOT / "logs" / "queue.log", "a", encoding="utf-8")
def log(message):
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    queue_log.write(line + "\n")
    queue_log.flush()

def mean_error(config):
    """The 'mean' row of the config's results CSV, or None."""
    path = result_csv_path(config.stem)
    if not path.exists():
        return None
    rows = {row["corruption"]: row for row in csv.DictReader(open(path))}
    return float(rows["mean"]["error"]) if "mean" in rows else None

log("=" * 70)
log(f"QUEUE: {len(configs)} configs" + (f"  (smoke test, --max-batches {args.max_batches})" if args.max_batches else ""))
summary, t_queue = [], time.perf_counter()
for n, config in enumerate(configs, start=1):
    if not args.force and not args.max_batches and mean_error(config) is not None:
        log(f"[{n}/{len(configs)}] SKIP  {config.name}  (results exist)")
        summary.append((config.stem, "skipped", mean_error(config), 0.0))
        continue
    log(f"[{n}/{len(configs)}] START {config.name}")
    command = [sys.executable, str(ROOT / "scripts" / "run_tta.py"), str(config), "--log-every", "50"]
    if args.max_batches:
        command += ["--max-batches", str(args.max_batches)]
    t = time.perf_counter()
    code = subprocess.run(command, cwd=ROOT).returncode
    minutes = (time.perf_counter() - t) / 60
    status = "ok" if code == 0 else f"FAILED (exit {code})"
    log(f"[{n}/{len(configs)}] {status:<5} {config.name}  {minutes:.1f} min")
    # a smoke test saves nothing, so any CSV on disk belongs to an earlier full run: do not show it
    summary.append((config.stem, status, None if args.max_batches else mean_error(config), minutes))

log("-" * 70)
log(f"{'config':<44}{'status':<10}{'mean error':>11}{'min':>6}")
for stem, status, err, minutes in summary:
    log(f"{stem:<44}{status:<10}{'' if err is None else f'{err:.2f}':>11}{minutes:6.1f}")
failed = sum(1 for _, s, _, _ in summary if s.startswith("FAILED"))
log(f"QUEUE DONE in {(time.perf_counter() - t_queue) / 60:.1f} min: {failed} failed")
queue_log.close()
sys.exit(1 if failed else 0)
