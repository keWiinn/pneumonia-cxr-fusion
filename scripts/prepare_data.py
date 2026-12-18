"""Build patient-level and image-level splits and cache resized arrays.

    python scripts/prepare_data.py --src <path>/chest_xray --out data/cache

<src> must contain train/, val/ and test/ folders, each with NORMAL/ and
PNEUMONIA/ subfolders (the layout of the Kaggle archive). The official val/
folder only has 16 images, so it is merged into the training pool before
re-splitting; the official test/ folder is kept untouched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cxrfusion.data import build_cache, image_split, patient_split, scan_folder, split_summary  # noqa: E402
from cxrfusion.utils import save_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", default=Path("data/cache"), type=Path)
    ap.add_argument("--size", default=256, type=int)
    ap.add_argument("--val-frac", default=0.10, type=float)
    ap.add_argument("--seed", default=42, type=int)
    args = ap.parse_args()

    pool = scan_folder(args.src / "train") + scan_folder(args.src / "val")
    test = scan_folder(args.src / "test")
    args.out.mkdir(parents=True, exist_ok=True)

    info = {"pool_images": len(pool), "pool_patients": len({r.patient for r in pool}),
            "test_images": len(test), "test_patients": len({r.patient for r in test}),
            "pool_test_shared_patients": len({r.patient for r in pool} & {r.patient for r in test})}

    for name, fn in (("patient", patient_split), ("image", image_split)):
        tr, va = fn(pool, args.val_frac, args.seed)
        info[name] = split_summary(tr, va)
        print(name, info[name])
        build_cache(tr, args.out / f"train_{name}.npz", args.size)
        build_cache(va, args.out / f"val_{name}.npz", args.size)

    build_cache(test, args.out / "test.npz", args.size)
    save_json(info, args.out / "split_info.json")
    print(info)


if __name__ == "__main__":
    main()
