"""
core/encoder.py
Batch encoder — walks the dataset directory and builds encodings.pkl.

Usage (standalone):
    python -m core.encoder
Or via script:
    python scripts/train_encodings.py
"""

import logging
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from utils.face_utils import build_encodings_from_dataset, save_encodings, load_encodings

logger = logging.getLogger(__name__)


class Encoder:
    """
    Manages the encoding lifecycle:
      • Build encodings from the dataset directory
      • Save to disk
      • Load from disk for use by the recognizer
    """

    def __init__(
        self,
        dataset_dir:    Path = None,
        encodings_file: Path = None,
    ):
        self.dataset_dir    = Path(dataset_dir or config.DATASET_DIR)
        self.encodings_file = Path(encodings_file or config.ENCODINGS_FILE)
        self._data          = None   # cached {"encodings": [...], "names": [...]}

    # ── Build ──────────────────────────────────────────────────────────────────

    def build(self, save: bool = True) -> dict:
        """
        Scan dataset, generate 128-d encodings for every face image.

        Args:
            save: Persist to encodings_file immediately.

        Returns:
            Encodings dict  {"encodings": [...], "names": [...]}
        """
        logger.info(f"Starting encoding build from: {self.dataset_dir}")

        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")

        data = build_encodings_from_dataset(self.dataset_dir)
        self._data = data

        n_people   = len(set(data["names"]))
        n_encodings = len(data["encodings"])
        logger.info(f"Build complete — {n_encodings} encodings for {n_people} people")

        if save:
            self.save()

        return data

    # ── Save / load ────────────────────────────────────────────────────────────

    def save(self) -> None:
        """Save current encodings to disk."""
        if self._data is None:
            raise RuntimeError("No encodings to save. Call build() first.")
        save_encodings(self._data, self.encodings_file)
        logger.info(f"Encodings saved → {self.encodings_file}")

    def load(self) -> dict:
        """
        Load encodings from disk into memory.
        Returns cached copy if already loaded.
        """
        if self._data is not None:
            return self._data

        self._data = load_encodings(self.encodings_file)
        n = len(self._data.get("names", []))

        if n == 0:
            logger.warning(
                "Encodings file is empty or missing. "
                "Run: python scripts/train_encodings.py"
            )
        else:
            logger.info(f"Encodings loaded — {n} entries")

        return self._data

    # ── Incremental add ────────────────────────────────────────────────────────

    def add_person(self, name: str, image_dir: Path) -> int:
        """
        Encode images for a single new person and append to existing encodings.
        Does NOT require a full re-build.

        Args:
            name:      Person name (must match their dataset subdirectory).
            image_dir: Path to folder containing their face images.

        Returns:
            Number of new encodings added.
        """
        from utils.face_utils import encode_face_image

        image_dir = Path(image_dir)
        if not image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {image_dir}")

        # Load existing
        data = self.load()

        images = list(image_dir.glob("*.[jJpPbB][pPnNmM][gGpPpP]*"))
        added  = 0

        for img_path in images:
            enc = encode_face_image(img_path)
            if enc is not None:
                data["encodings"].append(enc)
                data["names"].append(name)
                added += 1

        if added > 0:
            self._data = data
            self.save()
            logger.info(f"Added {added} encodings for '{name}'")
        else:
            logger.warning(f"No valid face encodings found for '{name}' in {image_dir}")

        return added

    def remove_person(self, name: str) -> int:
        """
        Remove all encodings for a given person.
        Returns number of encodings removed.
        """
        data = self.load()
        original_count = len(data["names"])

        pairs   = [(e, n) for e, n in zip(data["encodings"], data["names"]) if n != name]
        if pairs:
            encs, names = zip(*pairs)
            data["encodings"] = list(encs)
            data["names"]     = list(names)
        else:
            data["encodings"] = []
            data["names"]     = []

        removed = original_count - len(data["names"])
        if removed > 0:
            self._data = data
            self.save()
            logger.info(f"Removed {removed} encodings for '{name}'")
        else:
            logger.warning(f"No encodings found for '{name}'")

        return removed

    # ── Info ───────────────────────────────────────────────────────────────────

    def summary(self) -> dict:
        """
        Return a summary of currently loaded encodings.
        """
        data     = self.load()
        names    = data.get("names", [])
        per_person = {}
        for n in names:
            per_person[n] = per_person.get(n, 0) + 1

        return {
            "total_encodings": len(names),
            "total_people":    len(per_person),
            "per_person":      per_person,
        }

    @property
    def data(self) -> dict:
        """Lazy-load and return encodings data."""
        return self.load()


# ── Standalone run ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import colorama
    colorama.init()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    enc = Encoder()
    data = enc.build()
    s = enc.summary()

    print(f"\n{'─'*40}")
    print(f"  People encoded : {s['total_people']}")
    print(f"  Total encodings: {s['total_encodings']}")
    print(f"{'─'*40}")
    for person, count in s["per_person"].items():
        print(f"  {person:<25} {count:>3} images")
    print(f"{'─'*40}\n")