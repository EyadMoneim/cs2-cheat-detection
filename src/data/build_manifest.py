"""Build a read-only manifest CSV for original, non-augmented CS2 Parquet files.

This script inspects filenames and filesystem metadata only. It never reads
Parquet file contents and never modifies, moves, renames, deletes, or copies
any files in the original dataset directory.

Verified filename pattern (100% of files across both class folders):
    {src}-{class_tag}-file_{file_num}-Player_{player_num}-kill_{kill_num}[_aug{aug_num}].parquet

Where:
    - src: Dataset demo collection ("cdata" or "ncdata").
    - class_tag: "cheater" (in folder "cheater") or "notcheater" (in folder "not_cheater").
    - file_{file_num}: Demo/match index scoped to `src` (not globally unique across sources).
    - Player_{player_num}: Match-local anonymized player slot (1..10 within a single match,
      NOT a globally unique Steam/account ID across matches).
    - kill_{kill_num}: Kill event index scoped to (src, file_{file_num}, Player_{player_num}).
    - _aug{aug_num}: Optional augmentation suffix (`aug0`/`aug1`/`aug2` for cheater,
      `aug0` for not_cheater). Augmented files are excluded from this manifest.

Grouping strategy:
    `group_id = f"{src}_{match_id}"` (e.g., `cdata_file_0`, `ncdata_file_0`).
    1. Including `src` prevents collisions between `cdata` and `ncdata`, which both
       number demo files starting from `file_0`.
    2. Omitting class from `group_id` keeps cheater and non-cheater players from the
       same physical `cdata` demo file in the same match group, preventing match-level
       train/test leakage during future grouped splitting.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Dict, Iterable, List, Optional, Tuple


# Default paths for the CS2 Cheat Detection project
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = Path(
    r"D:\UNI\Fifth Semester\ML\dataset\context_windows_256\context_windows_256"
)
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "data" / "interim" / "dataset_manifest.csv"

# Expected class folder mapping and audited original counts
CLASS_FOLDER_CONFIG: Dict[str, Dict[str, object]] = {
    "cheater": {
        "label": 1,
        "expected_tag": "cheater",
        "expected_original_count": 18_423,
        "expected_aug_variants": {"aug0", "aug1", "aug2"},
    },
    "not_cheater": {
        "label": 0,
        "expected_tag": "notcheater",
        "expected_original_count": 72_284,
        "expected_aug_variants": {"aug0"},
    },
}
EXPECTED_TOTAL_ORIGINAL = 90_707

# Verified canonical filename regex
FILENAME_PATTERN = re.compile(
    r"^(?P<src>cdata|ncdata)"
    r"-(?P<class_tag>cheater|notcheater)"
    r"-file_(?P<file_num>\d+)"
    r"-Player_(?P<player_num>\d+)"
    r"-kill_(?P<kill_num>\d+)"
    r"(?:_(?P<aug_variant>aug\d+))?"
    r"\.parquet$"
)

MANIFEST_COLUMNS = [
    "filepath",
    "label",
    "class_name",
    "src",
    "match_id",
    "player_id",
    "kill_id",
    "group_id",
    "file_size_bytes",
    "is_augmented",
]


@dataclass(frozen=True)
class ManifestRecord:
    """One original, non-augmented Parquet sample in the dataset manifest."""

    filepath: str
    label: int
    class_name: str
    src: str
    match_id: str
    player_id: str
    kill_id: str
    group_id: str
    file_size_bytes: int
    is_augmented: bool
    # Internal numeric sort keys (not written as extra columns)
    _file_num: int
    _player_num: int
    _kill_num: int

    def to_csv_row(self) -> Dict[str, object]:
        """Convert record to a dictionary matching MANIFEST_COLUMNS."""
        return {
            "filepath": self.filepath,
            "label": self.label,
            "class_name": self.class_name,
            "src": self.src,
            "match_id": self.match_id,
            "player_id": self.player_id,
            "kill_id": self.kill_id,
            "group_id": self.group_id,
            "file_size_bytes": self.file_size_bytes,
            "is_augmented": self.is_augmented,
        }


def discover_class_folders(dataset_root: Path) -> List[Path]:
    """Discover and validate immediate class subdirectories under dataset_root."""
    if not dataset_root.exists() or not dataset_root.is_dir():
        raise FileNotFoundError(
            f"Dataset root does not exist or is not a directory: {dataset_root}"
        )

    discovered_dirs = sorted(
        entry for entry in dataset_root.iterdir() if entry.is_dir()
    )
    discovered_names = {d.name for d in discovered_dirs}
    expected_names = set(CLASS_FOLDER_CONFIG.keys())

    if discovered_names != expected_names:
        raise ValueError(
            "Discovered class folders do not match expected folders. "
            f"Expected {sorted(expected_names)}, found {sorted(discovered_names)}."
        )

    return discovered_dirs


def scan_dataset(
    dataset_root: Path,
) -> Tuple[List[ManifestRecord], Counter, Counter, List[str]]:
    """Scan class folders, parse filenames, and separate original vs augmented files.

    Returns:
        records: List of original (non-augmented) ManifestRecord entries.
        excluded_aug_counts: Counter keyed by (class_name, src, aug_variant).
        folder_total_counts: Counter of all scanned files per class_name.
        warnings_list: List of non-fatal informational warnings, if any.
    """
    class_folders = discover_class_folders(dataset_root)

    records: List[ManifestRecord] = []
    excluded_aug_counts: Counter = Counter()
    folder_total_counts: Counter = Counter()
    warnings_list: List[str] = []

    unmatched_files: List[str] = []
    tag_mismatches: List[str] = []
    unexpected_aug_files: List[str] = []
    non_file_entries: List[str] = []

    for class_dir in class_folders:
        class_name = class_dir.name
        cfg = CLASS_FOLDER_CONFIG[class_name]
        label = int(cfg["label"])
        expected_tag = str(cfg["expected_tag"])
        expected_aug_variants = set(cfg["expected_aug_variants"])

        # Use os.scandir for fast, low-memory enumeration without opening files
        with os.scandir(class_dir) as entries:
            for entry in entries:
                if not entry.is_file():
                    non_file_entries.append(entry.path)
                    continue

                folder_total_counts[class_name] += 1
                match = FILENAME_PATTERN.match(entry.name)
                if match is None:
                    unmatched_files.append(entry.path)
                    continue

                parsed = match.groupdict()
                src = parsed["src"]
                class_tag = parsed["class_tag"]
                aug_variant: Optional[str] = parsed["aug_variant"]

                if class_tag != expected_tag:
                    tag_mismatches.append(entry.path)
                    continue

                # Exclude augmented variants from the initial manifest
                if aug_variant is not None:
                    if aug_variant not in expected_aug_variants:
                        unexpected_aug_files.append(entry.path)
                    excluded_aug_counts[(class_name, src, aug_variant)] += 1
                    continue

                file_num = int(parsed["file_num"])
                player_num = int(parsed["player_num"])
                kill_num = int(parsed["kill_num"])

                match_id = f"file_{file_num}"
                player_id = f"Player_{player_num}"
                kill_id = f"kill_{kill_num}"
                # Combine source + match_id to prevent cdata/ncdata collisions
                # while keeping players from the same physical cdata match together.
                group_id = f"{src}_{match_id}"

                file_size_bytes = entry.stat().st_size

                records.append(
                    ManifestRecord(
                        filepath=os.path.abspath(entry.path),
                        label=label,
                        class_name=class_name,
                        src=src,
                        match_id=match_id,
                        player_id=player_id,
                        kill_id=kill_id,
                        group_id=group_id,
                        file_size_bytes=file_size_bytes,
                        is_augmented=False,
                        _file_num=file_num,
                        _player_num=player_num,
                        _kill_num=kill_num,
                    )
                )

    # Fail clearly if any unexpected filesystem entries or filename anomalies exist
    errors: List[str] = []
    if non_file_entries:
        errors.append(
            f"Found {len(non_file_entries)} non-file entries inside class folders "
            f"(first 5: {non_file_entries[:5]})."
        )
    if unmatched_files:
        errors.append(
            f"Found {len(unmatched_files)} files that did not match the verified "
            f"filename pattern (first 5: {unmatched_files[:5]})."
        )
    if tag_mismatches:
        errors.append(
            f"Found {len(tag_mismatches)} files whose filename class tag contradicted "
            f"their parent folder (first 5: {tag_mismatches[:5]})."
        )
    if unexpected_aug_files:
        errors.append(
            f"Found {len(unexpected_aug_files)} files with unexpected augmentation "
            f"suffixes (first 5: {unexpected_aug_files[:5]})."
        )

    if errors:
        raise ValueError("Dataset scan failed validation:\n- " + "\n- ".join(errors))

    # Deterministic ordering for clean, reproducible CSV output
    records.sort(
        key=lambda r: (
            r.class_name,
            r.src,
            r._file_num,
            r._player_num,
            r._kill_num,
        )
    )

    return records, excluded_aug_counts, folder_total_counts, warnings_list


def validate_records(
    records: List[ManifestRecord],
) -> Dict[str, object]:
    """Validate counts, paths, augmentation flags, and group_id integrity.

    Raises ValueError if any critical expectation fails.
    """
    errors: List[str] = []

    total_rows = len(records)
    class_counts = Counter(r.class_name for r in records)
    label_counts = Counter(r.label for r in records)
    source_counts = Counter(r.src for r in records)
    class_source_counts = Counter((r.class_name, r.src) for r in records)

    # 1. Validate total and per-class counts strictly
    if total_rows != EXPECTED_TOTAL_ORIGINAL:
        errors.append(
            f"Total original row count mismatch: expected {EXPECTED_TOTAL_ORIGINAL:,}, "
            f"got {total_rows:,}."
        )

    for class_name, cfg in CLASS_FOLDER_CONFIG.items():
        expected_cnt = int(cfg["expected_original_count"])
        actual_cnt = class_counts[class_name]
        if actual_cnt != expected_cnt:
            errors.append(
                f"Class '{class_name}' count mismatch: expected {expected_cnt:,}, "
                f"got {actual_cnt:,}."
            )

    # 2. Check for duplicate file paths
    seen_paths = set()
    duplicate_paths = []
    for r in records:
        norm_path = os.path.normcase(os.path.normpath(r.filepath))
        if norm_path in seen_paths:
            duplicate_paths.append(r.filepath)
        else:
            seen_paths.add(norm_path)
    if duplicate_paths:
        errors.append(
            f"Found {len(duplicate_paths)} duplicate filepaths "
            f"(first 5: {duplicate_paths[:5]})."
        )

    # 3. Verify every manifest filepath exists and is non-empty
    missing_files = [r.filepath for r in records if not os.path.isfile(r.filepath)]
    if missing_files:
        errors.append(
            f"Found {len(missing_files)} missing files "
            f"(first 5: {missing_files[:5]})."
        )

    zero_byte_files = [r.filepath for r in records if r.file_size_bytes <= 0]
    if zero_byte_files:
        errors.append(
            f"Found {len(zero_byte_files)} zero-byte files "
            f"(first 5: {zero_byte_files[:5]})."
        )

    # 4. Verify zero augmented files entered the manifest
    aug_flagged = [r.filepath for r in records if r.is_augmented]
    aug_named = [
        r.filepath
        for r in records
        if re.search(r"_aug\d+\.parquet$", os.path.basename(r.filepath), re.IGNORECASE)
    ]
    if aug_flagged or aug_named:
        errors.append(
            f"Augmented files detected in manifest: flagged={len(aug_flagged)}, "
            f"filename_match={len(aug_named)}."
        )

    # 5. Validate group_id completeness and check for suspicious collisions
    missing_group_ids = [r.filepath for r in records if not r.group_id]
    if missing_group_ids:
        errors.append(f"Found {len(missing_group_ids)} rows with missing group_id.")

    sources_per_group: Dict[str, set] = defaultdict(set)
    classes_per_group: Dict[str, set] = defaultdict(set)
    labels_per_group_player: Dict[Tuple[str, str], set] = defaultdict(set)
    sample_key_counts: Counter = Counter()
    group_sizes: Counter = Counter()

    for r in records:
        sources_per_group[r.group_id].add(r.src)
        classes_per_group[r.group_id].add(r.class_name)
        labels_per_group_player[(r.group_id, r.player_id)].add(r.label)
        sample_key_counts[(r.group_id, r.player_id, r.kill_id)] += 1
        group_sizes[r.group_id] += 1

    # No group_id may ever mix cdata and ncdata
    cross_source_groups = [
        gid for gid, srcs in sources_per_group.items() if len(srcs) > 1
    ]
    if cross_source_groups:
        errors.append(
            f"Found {len(cross_source_groups)} group_ids colliding across sources: "
            f"{cross_source_groups[:5]}"
        )

    # No (group_id, player_id) may ever have conflicting labels (cheater + not_cheater)
    conflicting_player_labels = [
        gp for gp, lbls in labels_per_group_player.items() if len(lbls) > 1
    ]
    if conflicting_player_labels:
        errors.append(
            f"Found {len(conflicting_player_labels)} (group_id, player_id) pairs with "
            f"conflicting class labels (first 5: {conflicting_player_labels[:5]})."
        )

    # No duplicate (group_id, player_id, kill_id) composite keys
    duplicate_sample_keys = [
        k for k, cnt in sample_key_counts.items() if cnt > 1
    ]
    if duplicate_sample_keys:
        errors.append(
            f"Found {len(duplicate_sample_keys)} duplicate (group_id, player_id, kill_id) "
            f"keys (first 5: {duplicate_sample_keys[:5]})."
        )

    # ncdata groups must only contain not_cheater
    ncdata_mixed_groups = [
        gid
        for gid, classes in classes_per_group.items()
        if gid.startswith("ncdata_") and len(classes) > 1
    ]
    if ncdata_mixed_groups:
        errors.append(
            f"Found {len(ncdata_mixed_groups)} ncdata groups containing multiple classes: "
            f"{ncdata_mixed_groups[:5]}"
        )

    if errors:
        raise ValueError("Manifest validation failed:\n- " + "\n- ".join(errors))

    # Compute informative group stats
    cdata_shared_class_groups = [
        gid
        for gid, classes in classes_per_group.items()
        if gid.startswith("cdata_") and len(classes) > 1
    ]
    cdata_only_cheater_groups = [
        gid
        for gid, classes in classes_per_group.items()
        if gid.startswith("cdata_") and classes == {"cheater"}
    ]
    cdata_only_not_cheater_groups = [
        gid
        for gid, classes in classes_per_group.items()
        if gid.startswith("cdata_") and classes == {"not_cheater"}
    ]
    ncdata_groups = [gid for gid in classes_per_group if gid.startswith("ncdata_")]
    sizes_list = list(group_sizes.values())

    return {
        "total_rows": total_rows,
        "class_counts": dict(class_counts),
        "label_counts": dict(label_counts),
        "source_counts": dict(source_counts),
        "class_source_counts": {
            f"{cls} | {src}": cnt for (cls, src), cnt in sorted(class_source_counts.items())
        },
        "duplicate_paths": len(duplicate_paths),
        "missing_files": len(missing_files),
        "zero_byte_files": len(zero_byte_files),
        "augmented_in_manifest": len(aug_flagged) + len(aug_named),
        "missing_group_ids": len(missing_group_ids),
        "cross_source_group_collisions": len(cross_source_groups),
        "conflicting_player_labels": len(conflicting_player_labels),
        "duplicate_sample_keys": len(duplicate_sample_keys),
        "total_unique_groups": len(group_sizes),
        "cdata_unique_groups": (
            len(cdata_shared_class_groups)
            + len(cdata_only_cheater_groups)
            + len(cdata_only_not_cheater_groups)
        ),
        "cdata_shared_class_groups": len(cdata_shared_class_groups),
        "cdata_only_cheater_groups": len(cdata_only_cheater_groups),
        "cdata_only_not_cheater_groups": len(cdata_only_not_cheater_groups),
        "ncdata_unique_groups": len(ncdata_groups),
        "group_size_min": min(sizes_list),
        "group_size_median": median(sizes_list),
        "group_size_max": max(sizes_list),
    }


def write_manifest_csv(records: Iterable[ManifestRecord], output_path: Path) -> None:
    """Write manifest records to CSV and verify the written file row count."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    record_list = list(records)

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for record in record_list:
            writer.writerow(record.to_csv_row())

    # Lightweight read-back verification of CSV header and line count
    with output_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.reader(csv_file)
        header = next(reader, None)
        if header != MANIFEST_COLUMNS:
            raise ValueError(
                f"Written CSV header mismatch. Expected {MANIFEST_COLUMNS}, got {header}."
            )
        written_rows = sum(1 for _ in reader)

    if written_rows != len(record_list):
        raise ValueError(
            f"Written CSV row count mismatch. Expected {len(record_list):,}, "
            f"got {written_rows:,}."
        )


def print_summary(
    dataset_root: Path,
    output_path: Path,
    stats: Dict[str, object],
    excluded_aug_counts: Counter,
    folder_total_counts: Counter,
) -> None:
    """Print a clear, human-readable summary of the generated manifest."""
    total_excluded_aug = sum(excluded_aug_counts.values())
    total_scanned = sum(folder_total_counts.values())

    print("=" * 72)
    print("CS2 Cheat Detection — Original Dataset Manifest Summary")
    print("=" * 72)
    print(f"Dataset root : {dataset_root}")
    print(f"Output CSV   : {output_path}")
    print(f"Files scanned: {total_scanned:,} total ({stats['total_rows']:,} original + {total_excluded_aug:,} augmented excluded)")
    print()

    print("1. Included Original Files by Class:")
    for class_name in ("cheater", "not_cheater"):
        label = CLASS_FOLDER_CONFIG[class_name]["label"]
        cnt = stats["class_counts"].get(class_name, 0)
        pct = (cnt / stats["total_rows"]) * 100.0
        print(f"   - {class_name:<12} (label={label}): {cnt:>7,} ({pct:5.2f}%)")
    print(f"   - {'TOTAL':<22}: {stats['total_rows']:>7,} (100.00%)")
    print()

    print("2. Included Original Files by Source (src):")
    for src, cnt in sorted(stats["source_counts"].items()):
        pct = (cnt / stats["total_rows"]) * 100.0
        print(f"   - {src:<12}: {cnt:>7,} ({pct:5.2f}%)")
    print()

    print("3. Included Original Files by Class and Source:")
    for combo, cnt in stats["class_source_counts"].items():
        print(f"   - {combo:<24}: {cnt:>7,}")
    print()

    print("4. Excluded Augmented Variants:")
    for (cls, src, aug_var), cnt in sorted(excluded_aug_counts.items()):
        print(f"   - {cls:<12} | {src:<6} | {aug_var}: {cnt:>7,}")
    print(f"   - {'TOTAL EXCLUDED':<29}: {total_excluded_aug:>7,}")
    print()

    print("5. Grouping & Integrity Checks:")
    print(f"   - Duplicate filepaths             : {stats['duplicate_paths']}")
    print(f"   - Missing files                   : {stats['missing_files']}")
    print(f"   - Zero-byte files                 : {stats['zero_byte_files']}")
    print(f"   - Augmented files in manifest     : {stats['augmented_in_manifest']}")
    print(f"   - Missing group_ids               : {stats['missing_group_ids']}")
    print(f"   - Cross-source group collisions   : {stats['cross_source_group_collisions']}")
    print(f"   - Conflicting (group,player) label: {stats['conflicting_player_labels']}")
    print(f"   - Duplicate (group,player,kill)   : {stats['duplicate_sample_keys']}")
    print(f"   - Total unique group_ids          : {stats['total_unique_groups']:,}")
    print(f"       * cdata groups                : {stats['cdata_unique_groups']:,} "
          f"({stats['cdata_shared_class_groups']} shared across cheater & not_cheater, "
          f"{stats['cdata_only_cheater_groups']} cheater-only, "
          f"{stats['cdata_only_not_cheater_groups']} not_cheater-only)")
    print(f"       * ncdata groups               : {stats['ncdata_unique_groups']:,} (all not_cheater)")
    print(f"   - Samples per group_id (min/med/max): "
          f"{stats['group_size_min']} / {stats['group_size_median']:.1f} / {stats['group_size_max']}")
    print()

    print("6. Filename Parsing Notes & Limitations:")
    print("   - `match_id` (`file_<N>`) is only unique within its `src` (`cdata` vs `ncdata`).")
    print("     Always group by `group_id` (`{src}_{match_id}`), never by `match_id` alone.")
    print("   - `player_id` (`Player_1`..`Player_10`) is a match-local anonymized slot,")
    print("     NOT a globally unique Steam/account ID across different matches.")
    print("   - `kill_id` (`kill_<N>`) is local to (group_id, player_id), not globally unique.")
    print("   - Cheat subtype (e.g., Aimbot vs Movement Hack) is not encoded in filenames.")
    print("=" * 72)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse optional CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Build a read-only manifest CSV for original CS2 Parquet files."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Path to the original context_windows_256 dataset root directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Output CSV path (default: data/interim/dataset_manifest.csv).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point for building and validating the dataset manifest."""
    args = parse_args(argv)
    dataset_root = args.dataset_root.resolve()
    output_path = (
        args.output.resolve()
        if args.output.is_absolute()
        else (PROJECT_ROOT / args.output).resolve()
    )

    records, excluded_aug_counts, folder_total_counts, _ = scan_dataset(dataset_root)
    stats = validate_records(records)
    write_manifest_csv(records, output_path)
    print_summary(
        dataset_root=dataset_root,
        output_path=output_path,
        stats=stats,
        excluded_aug_counts=excluded_aug_counts,
        folder_total_counts=folder_total_counts,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
