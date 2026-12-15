#!/usr/bin/env python3
"""
CheXpert Binary Dataset Frontal View Filter
--------------------------------------------
Fast-streams existing CheXpert .bin datasets and extracts only Frontal view records
using metadata from CheXpert CSV. Avoids redundant JPEG decompression and resizing.
"""

import os
import sys
import csv
import struct
import time

def filter_bin_dataset(bin_path, csv_path, out_bin_path=None):
    in_place = out_bin_path is None
    final_path = bin_path if in_place else out_bin_path
    temp_out_path = final_path + ".tmp"

    print("=" * 70)
    print(f"Filtering dataset: {bin_path}")
    print(f"Reference CSV:     {csv_path}")
    print("=" * 70)

    if not os.path.exists(bin_path):
        print(f"Error: {bin_path} not found.")
        sys.exit(1)
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        sys.exit(1)

    print("1. Scanning CSV metadata for Frontal views...")
    frontal_flags = []
    with open(csv_path, "r", encoding="utf-8") as f_csv:
        reader = csv.DictReader(f_csv)
        for row in reader:
            view = row.get("Frontal/Lateral", "").strip().lower()
            frontal_flags.append(view == "frontal")

    total_csv_samples = len(frontal_flags)
    if total_csv_samples == 0:
        raise ValueError(f"No CSV records found in '{csv_path}'")
    frontal_count = sum(frontal_flags)
    lateral_count = total_csv_samples - frontal_count

    print(f"   Total CSV records:   {total_csv_samples:,}")
    print(f"   Frontal records:     {frontal_count:,} ({frontal_count / total_csv_samples * 100:.2f}%)")
    print(f"   Lateral records:     {lateral_count:,} ({lateral_count / total_csv_samples * 100:.2f}%)")

    print("2. Inspecting input binary header...")
    with open(bin_path, "rb") as f_in:
        header = f_in.read(64)
        if len(header) < 64:
            raise ValueError(f"Invalid header size: {len(header)}")

        magic, total_samples, height, width, channels, num_classes, record_size = struct.unpack("<4sIIIIII", header[:28])

        print(f"   Magic:        {magic.decode('ascii', errors='ignore')}")
        print(f"   Samples:      {total_samples:,}")
        print(f"   Dimensions:   {width}x{height} (Channels: {channels})")
        print(f"   Classes:      {num_classes}")
        print(f"   Record size:  {record_size:,} bytes")

        if magic != b"CHX1":
            raise ValueError(f"Unexpected magic: {magic}")
        if total_samples != total_csv_samples:
            raise ValueError(f"Total samples mismatch: .bin has {total_samples}, CSV has {total_csv_samples}")

    print(f"3. Streaming and writing {frontal_count:,} Frontal records to temp file: {temp_out_path}...")
    start_time = time.time()

    new_header = struct.pack(
        "<4sIIIIII36x",
        b"CHX1",
        frontal_count,
        height,
        width,
        channels,
        num_classes,
        record_size
    )

    CHUNK_RECORDS = 500
    written_count = 0

    os.makedirs(os.path.dirname(os.path.abspath(final_path)), exist_ok=True)
    try:
        with open(bin_path, "rb") as f_in, open(temp_out_path, "wb") as f_out:
            f_out.write(new_header)
            f_in.seek(64)

            idx = 0
            while idx < total_samples:
                batch_count = min(CHUNK_RECORDS, total_samples - idx)
                batch_data = f_in.read(batch_count * record_size)
                if len(batch_data) != batch_count * record_size:
                    raise IOError(f"Unexpected EOF at record {idx}")

                frontal_chunks = []
                for b in range(batch_count):
                    if frontal_flags[idx + b]:
                        offset = b * record_size
                        frontal_chunks.append(batch_data[offset:offset + record_size])

                if frontal_chunks:
                    f_out.write(b"".join(frontal_chunks))
                    written_count += len(frontal_chunks)

                idx += batch_count
                if idx % 10000 == 0 or idx == total_samples:
                    elapsed = time.time() - start_time
                    mb_s = (written_count * record_size) / (1024 * 1024 * max(elapsed, 0.001))
                    pct = (written_count / frontal_count * 100.0) if frontal_count > 0 else 100.0
                    print(f"   Processed {idx:,}/{total_samples:,} records | Written: {written_count:,}/{frontal_count:,} ({pct:.1f}%) | Speed: {mb_s:.1f} MB/s", end="\r")

        print()
        elapsed = time.time() - start_time
        print(f"   Filtering completed in {elapsed:.2f}s ({written_count:,} records written).")

        expected_bytes = 64 + frontal_count * record_size
        actual_bytes = os.path.getsize(temp_out_path)
        if actual_bytes != expected_bytes:
            raise ValueError(f"Size mismatch: expected {expected_bytes} bytes, got {actual_bytes} bytes")
        print(f"   Verification passed: File size = {actual_bytes:,} bytes ({actual_bytes / (1024**3):.2f} GiB).")

        if in_place:
            print(f"4. Replacing original file '{bin_path}' with Frontal-only dataset...")
            backup_bin = bin_path + ".old"
            if os.path.exists(backup_bin):
                os.remove(backup_bin)
            os.replace(bin_path, backup_bin)
            try:
                os.replace(temp_out_path, bin_path)
            except Exception:
                if os.path.exists(backup_bin) and not os.path.exists(bin_path):
                    os.replace(backup_bin, bin_path)
                raise
            if os.path.exists(backup_bin):
                os.remove(backup_bin)
        else:
            print(f"4. Finalizing output file '{final_path}' (preserving '{bin_path}')...")
            os.replace(temp_out_path, final_path)
        print(f"   Successfully updated '{final_path}' (Total samples: {frontal_count:,}).")
    except Exception:
        if os.path.exists(temp_out_path):
            os.remove(temp_out_path)
        raise

    idx_path = os.path.splitext(final_path)[0] + ".idx"
    if os.path.exists(idx_path):
        os.remove(idx_path)
        print(f"   Removed obsolete index cache: '{idx_path}' (will be regenerated automatically by C++ engine).")

    print("=" * 70 + "\n")

if __name__ == "__main__":
    filter_bin_dataset("data/chexpert_val_320x320.bin", "data/chexpert-mini/valid.csv")

    filter_bin_dataset("data/chexpert_train_320x320.bin", "data/chexpert-mini/train.csv")
