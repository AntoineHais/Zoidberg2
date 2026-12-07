"""Audit local JPEGs without modifying them or loading saved model objects."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def subject_keys(name):
    pneumonia = re.fullmatch(r"person(\d+)_(bacteria|virus)_\d+(?:_\d+)?\.jpeg", name)
    if pneumonia:
        number, kind = pneumonia.groups()
        return f"pneumonia:{kind}:{number}", f"pneumonia:person:{number}"
    normal = re.fullmatch(r"(NORMAL2-IM|IM)-(\d+)-.*\.jpeg", name)
    if normal:
        prefix, number = normal.groups()
        return f"normal:{prefix}:{number}", f"normal:{prefix}:{number}"
    return None, None


def duplicate_groups(records, key, cross_split=False):
    groups = defaultdict(list)
    for row in records:
        groups[row[key]].append(row)
    result = []
    for value, rows in groups.items():
        if len(rows) > 1 and (not cross_split or len({r["split"] for r in rows}) > 1):
            result.append({"key": value, "files": [r["path"] for r in rows],
                           "splits": sorted({r["split"] for r in rows}),
                           "classes": sorted({r["class"] for r in rows})})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cached-data", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records, errors, ignored = [], [], []
    counts = {}
    for split in ["train", "val", "test"]:
        for label, cls in enumerate(["NORMAL", "PNEUMONIA"]):
            folder = args.dataset / split / cls
            counts[f"{split}/{cls}"] = 0
            if not folder.is_dir():
                errors.append({"path": f"{split}/{cls}", "error": "Missing directory"})
                continue
            for path in sorted(folder.iterdir()):
                relative = path.relative_to(args.dataset).as_posix()
                if not path.is_file() or path.suffix != ".jpeg":
                    ignored.append(relative)
                    continue
                try:
                    raw = path.read_bytes()
                    with Image.open(path) as image:
                        image.verify()
                    with Image.open(path) as image:
                        mode = image.mode
                        gray = image.convert("L")
                        gray.load()
                        pixels = np.asarray(gray)
                        vector = np.array(gray.resize((64, 64))) / 255.0
                    subject, ambiguous_subject = subject_keys(path.name)
                    records.append({"path": relative, "split": split, "class": cls,
                                    "label": label, "bytes": len(raw),
                                    "width": gray.width, "height": gray.height, "mode": mode,
                                    "sha256": sha256(raw),
                                    "gray_sha256": sha256(str(pixels.shape).encode() + pixels.tobytes()),
                                    "vector_sha256": sha256(vector.flatten().tobytes()),
                                    "subject_heuristic": subject, "subject_numeric": ambiguous_subject})
                    counts[f"{split}/{cls}"] += 1
                    if len(records) % 1000 == 0:
                        print(f"Audited {len(records)} images", flush=True)
                except Exception as exc:
                    errors.append({"path": relative, "error": str(exc)})
    report = {"counts": counts, "total_images": len(records), "bytes": sum(r["bytes"] for r in records),
              "corrupt_or_missing": errors, "ignored_files": ignored,
              "image_modes": dict(Counter(r["mode"] for r in records)),
              "unparsed_subjects": [r["path"] for r in records if r["subject_heuristic"] is None],
              "subject_warning": "Filename-derived identifiers are heuristics, not verified patient identifiers. Bacteria/virus person numbers may use different namespaces.",
              "duplicates": {}}
    for key in ["sha256", "gray_sha256", "vector_sha256", "subject_heuristic", "subject_numeric"]:
        groups = duplicate_groups(records, key)
        cross = duplicate_groups(records, key, cross_split=True)
        report["duplicates"][key] = {"groups": len(groups), "extra_copies": sum(len(g["files"])-1 for g in groups),
                                     "cross_split_groups": len(cross), "cross_split_details": cross,
                                     "same_split_examples": [g for g in groups if len(g["splits"]) == 1][:10]}
    if args.cached_data:
        report["cached_data"] = {}
        for split in ["train", "val", "test"]:
            X = np.load(args.cached_data / f"X_{split}.npy", mmap_mode="r", allow_pickle=False)
            y = np.load(args.cached_data / f"y_{split}.npy", mmap_mode="r", allow_pickle=False)
            observed = Counter((int(label), sha256(np.asarray(row, dtype=np.float64).tobytes())) for row, label in zip(X, y))
            expected = Counter((r["label"], r["vector_sha256"]) for r in records if r["split"] == split)
            report["cached_data"][split] = {"X_shape": list(X.shape), "y_shape": list(y.shape),
                                            "X_dtype": str(X.dtype), "y_dtype": str(y.dtype),
                                            "finite": bool(np.isfinite(X).all()),
                                            "min": float(X.min()), "max": float(X.max()),
                                            "class_counts": dict(zip(*[a.tolist() for a in np.unique(y, return_counts=True)])),
                                            "matching_rows_including_labels": sum((observed & expected).values()),
                                            "same_multiset_as_raw_preprocessing": observed == expected}
    manifest = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
    (args.output / "dataset-manifest.jsonl").write_text(manifest, encoding="utf-8")
    report["manifest_sha256"] = sha256(manifest.encode())
    (args.output / "dataset-audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    compact = {k: v for k, v in report.items() if k != "duplicates"}
    compact["duplicates"] = {key: {k: v for k, v in val.items() if not k.endswith("details") and not k.endswith("examples")} for key, val in report["duplicates"].items()}
    print(json.dumps(compact, indent=2), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
