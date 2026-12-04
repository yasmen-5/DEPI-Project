
"""
Analyze video distribution across a nested dataset.

Structure:
    <dataset_root>/<class_name>/<video>.mp4

Outputs:
    - Console distribution report
    - dataset_distribution.csv
    - dataset_distribution.png

Usage:
    python analyze_dataset.py
    python analyze_dataset.py --src "C:/path/to/dataset"
"""

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_SRC = str(Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "dataset - rebirth" / "dataset - rebirth")


def analyze_dataset(src_root: Path):

    if not src_root.exists() or not src_root.is_dir():
        raise FileNotFoundError(f"Dataset not found: {src_root}")

    results = []

    total_valid = 0
    total_invalid = 0

    class_dirs = sorted(
        [p for p in src_root.iterdir() if p.is_dir()]
    )

    for class_dir in class_dirs:

        valid = 0
        invalid = 0

        for video in class_dir.iterdir():

            if not video.is_file():
                continue

            if video.suffix.lower() != ".mp4":
                continue

            if video.stat().st_size > 0:
                valid += 1
            else:
                invalid += 1

        total_valid += valid
        total_invalid += invalid

        results.append({
            "Class": class_dir.name,
            "Valid Videos": valid,
            "Invalid Videos": invalid,
        })

    df = pd.DataFrame(results)

    if df.empty:
        print("No class folders found.")
        return

    df["Percentage"] = (
        df["Valid Videos"] / total_valid * 100
        if total_valid > 0 else 0
    )

    df = df.sort_values(
        "Valid Videos",
        ascending=False
    ).reset_index(drop=True)

    print("\n" + "=" * 65)
    print("DATASET DISTRIBUTION REPORT")
    print("=" * 65)

    print(f"\nDataset: {src_root}")
    print(f"Number of classes: {len(df)}")
    print(f"Total valid videos: {total_valid}")
    print(f"Total invalid videos: {total_invalid}")

    print("\n" + "-" * 65)
    print("CLASS DISTRIBUTION")
    print("-" * 65)

    for _, row in df.iterrows():

        bar_length = int(row["Percentage"] / 2)
        bar = "#" * bar_length

        print(
            f"{row['Class']:<22}"
            f"{int(row['Valid Videos']):>6} videos "
            f"{row['Percentage']:>7.2f}% "
            f"{bar}"
        )

    print("\n" + "-" * 65)
    print("DATASET STATISTICS")
    print("-" * 65)

    if total_valid > 0:

        max_class = df.loc[df["Valid Videos"].idxmax()]
        min_class = df.loc[df["Valid Videos"].idxmin()]

        mean_count = df["Valid Videos"].mean()
        median_count = df["Valid Videos"].median()

        print(
            f"Largest class: {max_class['Class']} "
            f"({int(max_class['Valid Videos'])} videos)"
        )

        print(
            f"Smallest class: {min_class['Class']} "
            f"({int(min_class['Valid Videos'])} videos)"
        )

        print(f"Average videos per class: {mean_count:.2f}")
        print(f"Median videos per class: {median_count:.2f}")

        if min_class["Valid Videos"] > 0:
            imbalance_ratio = (
                max_class["Valid Videos"] /
                min_class["Valid Videos"]
            )
            print(f"Imbalance ratio: {imbalance_ratio:.2f}:1")
        else:
            print("Imbalance ratio: Undefined (empty class detected)")

    else:
        print("No valid videos found.")

    # Save CSV report
    output_csv = src_root / "dataset_distribution.csv"
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"\nCSV report saved: {output_csv}")

    # Generate visualization
    plt.figure(figsize=(16, 9))

    plt.bar(
        df["Class"],
        df["Valid Videos"]
    )

    plt.xlabel("Class")
    plt.ylabel("Number of Videos")
    plt.title("Video Distribution Across Dataset Classes")

    plt.xticks(rotation=65, ha="right")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    output_plot = src_root / "dataset_distribution.png"
    plt.savefig(output_plot, dpi=300)
    plt.show()

    print(f"Distribution chart saved: {output_plot}")

    print("\nAnalysis completed.")


def main():

    parser = argparse.ArgumentParser(
        description="Analyze dataset class distribution."
    )

    parser.add_argument(
        "--src",
        default=DEFAULT_SRC,
        help="Source dataset root"
    )

    args = parser.parse_args()

    analyze_dataset(Path(args.src))


if __name__ == "__main__":
    main()

