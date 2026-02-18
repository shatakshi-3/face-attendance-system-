"""
scripts/train_encodings.py
Rebuild all face encodings from the dataset directory.

Run this after:
  • Adding new people
  • Adding more images to existing people
  • Deleting people from dataset

Usage:
    python scripts/train_encodings.py
    python scripts/train_encodings.py --show-summary
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from core.encoder import Encoder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


def main():
    parser = argparse.ArgumentParser(description="Train face encodings from dataset")
    parser.add_argument(
        "--show-summary", action="store_true",
        help="Print per-person encoding counts after training",
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=config.DATASET_DIR,
        help="Path to dataset directory",
    )
    parser.add_argument(
        "--output", type=Path, default=config.ENCODINGS_FILE,
        help="Output path for encodings.pkl",
    )
    args = parser.parse_args()

    print(f"\n{'═'*50}")
    print(f"  Encoding Training")
    print(f"  Dataset : {args.dataset_dir}")
    print(f"  Output  : {args.output}")
    print(f"{'═'*50}\n")

    if not args.dataset_dir.exists():
        print(f"  ✖ Dataset directory not found: {args.dataset_dir}")
        print(f"  Add face images first: python scripts/register_face.py --name 'Name'")
        sys.exit(1)

    encoder = Encoder(dataset_dir=args.dataset_dir, encodings_file=args.output)
    data    = encoder.build(save=True)

    if not data["encodings"]:
        print("\n  ✖ No face encodings generated.")
        print("  Check that dataset directory has subdirectories with face images.")
        sys.exit(1)

    summary = encoder.summary()
    print(f"\n  ✔ Training complete!")
    print(f"  People    : {summary['total_people']}")
    print(f"  Encodings : {summary['total_encodings']}")

    if args.show_summary:
        print(f"\n  {'Name':<30} {'Encodings':>10}")
        print(f"  {'─'*42}")
        for person, count in sorted(summary["per_person"].items()):
            print(f"  {person:<30} {count:>10}")

    print(f"\n  Run the system: python main.py\n")


if __name__ == "__main__":
    main()