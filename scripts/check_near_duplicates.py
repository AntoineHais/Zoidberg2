"""Screen split boundaries for visually similar 64x64 inputs (not patient IDs)."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn


def hashes(row):
    image = Image.fromarray(np.rint(row.reshape(64, 64) * 255).astype(np.uint8))
    small = np.asarray(image.resize((9, 8)), dtype=float)
    diff = small[:, 1:] > small[:, :-1]
    spectrum = dctn(np.asarray(image.resize((32, 32)), dtype=float), norm="ortho")[:8, :8]
    perceptual = spectrum > np.median(spectrum.ravel()[1:])
    return np.packbits(diff.ravel()), np.packbits(perceptual.ravel())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    bit_count = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)
    data = {}
    for split in ["train", "val", "test"]:
        X = np.load(repo / "data" / f"X_{split}.npy", mmap_mode="r")
        paths = [p for cls in ["NORMAL", "PNEUMONIA"]
                 for p in sorted((args.dataset / split / cls).glob("*.jpeg"))]
        assert len(paths) == len(X)
        pairs = [hashes(row) for row in X]
        data[split] = (paths, np.stack([h[0] for h in pairs]), np.stack([h[1] for h in pairs]))
    candidates = []
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        paths_a, d_a, p_a = data[a]
        paths_b, d_b, p_b = data[b]
        for i in range(len(paths_b)):
            d_distance = bit_count[np.bitwise_xor(d_a, d_b[i])].sum(axis=1)
            p_distance = bit_count[np.bitwise_xor(p_a, p_b[i])].sum(axis=1)
            for j in np.flatnonzero((d_distance <= 4) & (p_distance <= 4)):
                candidates.append({"a": paths_a[j].relative_to(args.dataset).as_posix(),
                                   "b": paths_b[i].relative_to(args.dataset).as_posix(),
                                   "dhash_distance": int(d_distance[j]), "phash_distance": int(p_distance[j])})
    report = {"input": "64x64 grayscale preprocessed arrays in sorted filename order",
              "threshold": "dHash <= 4 AND DCT pHash <= 4 (64 bits each)",
              "cross_split_candidate_pairs": len(candidates), "candidates": candidates,
              "limitation": "Heuristic screen only: no candidates does not prove absence of near-duplicates or patient overlap."}
    (repo / "reports/near-duplicate-screen.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
