"""Execute the complete final notebook, saving progress after every cell."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=14400)
    args = parser.parse_args()
    if args.jobs < 1 or args.threads < 1 or args.timeout < 1:
        parser.error("jobs, threads and timeout must be positive")
    repo = Path(__file__).resolve().parents[1]
    notebook_path = repo / "notebooks/Zoidberg.ipynb"
    report_dir = repo / "reports"
    report_dir.mkdir(exist_ok=True)
    runtime = repo / ".runtime"
    runtime.mkdir(exist_ok=True)
    for key, subdir in [("JUPYTER_RUNTIME_DIR", "jupyter"), ("IPYTHONDIR", "ipython"),
                        ("MPLCONFIGDIR", "matplotlib")]:
        location = runtime / subdir
        location.mkdir(exist_ok=True)
        os.environ[key] = str(location)
    print("Preparing Jupyter execution", flush=True)
    os.environ["ZOIDBERG_DATASET"] = str(args.dataset.resolve())
    os.environ["ZOIDBERG_N_JOBS"] = str(args.jobs)
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[variable] = str(args.threads)
    os.environ["LOKY_MAX_CPU_COUNT"] = str(args.threads)
    nb = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(nb)
    progress = {"started_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_sha256": hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
                "status": "running", "cells": [], "threads": args.threads}
    starts = {}

    def save():
        nbformat.write(nb, notebook_path)
        (report_dir / "execution.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")

    def on_start(cell, cell_index, **kwargs):
        if cell.cell_type == "code":
            starts[cell_index] = time.monotonic()
            progress["active_cell"] = cell_index
            progress["active_source"] = cell.source.splitlines()[0] if cell.source else ""
            save()
            print(f"START cell {cell_index}: {progress['active_source']}", flush=True)

    def on_done(cell, cell_index, **kwargs):
        if cell.cell_type == "code":
            elapsed = time.monotonic() - starts[cell_index]
            progress["cells"].append({"index": cell_index, "seconds": round(elapsed, 2),
                                      "execution_count": cell.execution_count})
            save()
            print(f"DONE cell {cell_index}: {elapsed:.1f}s", flush=True)
            for output in cell.get("outputs", []):
                if output.output_type == "stream":
                    print(output.text, end="", flush=True)

    km = KernelManager(kernel_name="python3")
    # Use this interpreter, not an unrelated user's default Jupyter kernel.
    km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client = NotebookClient(nb, km=km, timeout=args.timeout,
                            resources={"metadata": {"path": str(repo / "notebooks")}},
                            allow_errors=False, record_timing=True,
                            on_cell_start=on_start, on_cell_executed=on_done)
    try:
        print("Starting kernel and complete notebook execution", flush=True)
        client.execute()
        progress["status"] = "passed"
    except Exception as exc:
        progress["status"] = "failed"
        progress["error"] = str(exc)
        raise
    finally:
        progress["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        if km.has_kernel:
            km.shutdown_kernel(now=True)


if __name__ == "__main__":
    main()
