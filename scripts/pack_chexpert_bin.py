#!/usr/bin/env python3
"""
CheXpert Binary Dataset Packer (With Original Image Resolution Metadata)
------------------------------------------------------------------------
Packs CheXpert chest X-ray images, original resolutions, and multi-label annotations
into a high-performance, fixed-size binary file (.bin) for zero-decoding, maximum-throughput
training and Grad-CAM evaluation in C++/VulkanML.

Binary File Layout (Fixed Record Size):
========================================
[Header: 64 bytes]
  - magic:          char[4]   = "CHX1"
  - total_samples:  uint32_t  (N)
  - height:         uint32_t  (target normalized height, default 320)
  - width:          uint32_t  (target normalized width, default 320)
  - channels:       uint32_t  (1, Grayscale)
  - num_classes:    uint32_t  (14 CheXpert classes)
  - record_size:    uint32_t  (8 + num_classes * 4 + height * width * channels)
  - reserved:       char[36]  (zeros)

[Record 0..N-1: record_size bytes each]
  - orig_height:    uint32_t  (original image height before resizing)
  - orig_width:     uint32_t  (original image width before resizing)
  - labels:         float32[14] (1.0 = pos, 0.0 = neg/blank, -1.0 = uncertain)
  - image_pixels:   uint8_t[height * width] (grayscale values 0..255)
"""

import os
import sys
import csv
import struct
import argparse
import time
from multiprocessing import Pool, cpu_count
from PIL import Image

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

CHEXPERT_CLASSES = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices"
]

def process_chunk(args):
    """
    Worker function to process a batch of samples.
    args: (chunk_items, img_root, target_h, target_w)
    chunk_items: list of (rel_path, labels_list)
    """
    chunk_items, img_root, target_h, target_w = args
    results = []
    expected_img_size = target_h * target_w

    skipped = 0
    for rel_path, labels in chunk_items:
        if rel_path.startswith("CheXpert-v1.0-small/"):
            clean_rel = rel_path[len("CheXpert-v1.0-small/"):]
        else:
            clean_rel = rel_path

        full_path = os.path.join(img_root, clean_rel)

        orig_h, orig_w = target_h, target_w
        try:
            with Image.open(full_path) as img:
                orig_w, orig_h = img.size
                img_gray = img.convert("L")
                if img_gray.size != (target_w, target_h):
                    img_resized = img_gray.resize((target_w, target_h), Image.Resampling.BILINEAR)
                else:
                    img_resized = img_gray
                raw_pixels = img_resized.tobytes()
        except Exception:
            skipped += 1
            continue

        res_bytes = struct.pack("<II", orig_h, orig_w)
        label_bytes = struct.pack(f"<{len(labels)}f", *labels)

        results.append(res_bytes + label_bytes + raw_pixels)

    return b"".join(results), len(results), skipped

def main():
    parser = argparse.ArgumentParser(description="Pack CheXpert dataset into high-speed binary format (.bin)")
    parser.add_argument("--csv", type=str, default="data/chexpert-mini/train.csv", help="Path to CheXpert CSV")
    parser.add_argument("--img-root", type=str, default="data/chexpert-mini", help="Root folder containing images")
    parser.add_argument("--output", type=str, default="data/chexpert_train_320x320.bin", help="Output .bin file path")
    parser.add_argument("--height", type=int, default=320, help="Target image height")
    parser.add_argument("--width", type=int, default=320, help="Target image width")
    parser.add_argument("--workers", type=int, default=max(1, min(6, cpu_count() - 1)), help="Number of worker processes")
    parser.add_argument("--chunk-size", type=int, default=250, help="Number of samples per worker chunk")
    parser.add_argument("--frontal-only", action="store_true", default=True, help="Only include Frontal views (default: True)")
    parser.add_argument("--all-views", dest="frontal_only", action="store_false", help="Include both Frontal and Lateral views")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit number of samples (for quick testing)")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any image fails to load")

    args = parser.parse_args()

    print("=" * 70)
    print("CheXpert Binary Dataset Packer (With Original Image Resolution)")
    print("=" * 70)
    print(f"CSV Path:       {args.csv}")
    print(f"Image Root:     {args.img_root}")
    print(f"Output File:    {args.output}")
    print(f"Target Size:    {args.width}x{args.height} (Grayscale)")
    print(f"Workers:        {args.workers}")
    print(f"Chunk Size:     {args.chunk_size}")

    if not os.path.exists(args.csv):
        print(f"Error: CSV file not found at '{args.csv}'")
        sys.exit(1)

    print("\nReading CSV metadata via standard library...")
    items = []
    with open(args.csv, mode="r", encoding="utf-8") as f_csv:
        reader = csv.DictReader(f_csv)
        for row in reader:
            if args.frontal_only:
                view = row.get("Frontal/Lateral", "").strip().lower()
                if view != "frontal":
                    continue

            rel_path = row.get("Path", "")
            labels = []
            for col in CHEXPERT_CLASSES:
                val_str = row.get(col, "")
                if val_str is None or val_str.strip() == "":
                    val = 0.0
                else:
                    try:
                        val = float(val_str)
                    except ValueError:
                        val = 0.0
                labels.append(val)

            items.append((rel_path, labels))
            if args.max_samples is not None and len(items) >= args.max_samples:
                break

    total_samples = len(items)
    print(f"Total samples loaded from CSV: {total_samples}")
    if total_samples == 0:
        print("Error: No samples matched the CSV criteria.")
        sys.exit(1)

    num_classes = len(CHEXPERT_CLASSES)
    channels = 1
    metadata_bytes = 8
    record_size = metadata_bytes + num_classes * 4 + args.height * args.width * channels
    total_data_bytes = 64 + total_samples * record_size

    print(f"\nRecord format:  Orig Resolution (8 bytes) + {num_classes} float32 labels ({num_classes * 4} bytes) + "
          f"{args.height}x{args.width} pixels ({args.height * args.width} bytes)")
    print(f"Record size:    {record_size} bytes ({record_size / 1024:.2f} KB)")
    print(f"Estimated size: {total_data_bytes / (1024**3):.2f} GiB")

    chunks = []
    for i in range(0, total_samples, args.chunk_size):
        chunk_items = items[i:i + args.chunk_size]
        chunks.append((chunk_items, args.img_root, args.height, args.width))

    print(f"Dispatched into {len(chunks)} chunks across {args.workers} worker processes.\n")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    start_time = time.time()

    with open(args.output, "wb") as f_out:
        header = struct.pack(
            "<4sIIIIII36x",
            b"CHX1",
            total_samples,
            args.height,
            args.width,
            channels,
            num_classes,
            record_size
        )
        assert len(header) == 64, f"Header size must be exactly 64 bytes, got {len(header)}"
        f_out.write(header)

        written_samples = 0
        skipped_samples = 0
        processed_samples = 0
        with Pool(processes=args.workers) as pool:
            if HAS_TQDM:
                with tqdm(total=total_samples, desc="Packing Samples", unit="img") as pbar:
                    for chunk_bytes, count, skipped in pool.imap(process_chunk, chunks):
                        if chunk_bytes:
                            f_out.write(chunk_bytes)
                        written_samples += count
                        skipped_samples += skipped
                        processed_samples += count + skipped
                        pbar.update(count + skipped)
            else:
                for chunk_bytes, count, skipped in pool.imap(process_chunk, chunks):
                    if chunk_bytes:
                        f_out.write(chunk_bytes)
                    written_samples += count
                    skipped_samples += skipped
                    processed_samples += count + skipped
                    if processed_samples % 5000 == 0 or processed_samples == total_samples:
                        print(f"Processed {processed_samples}/{total_samples} samples (written={written_samples}, skipped={skipped_samples})...")

        if written_samples != total_samples:
            f_out.seek(0)
            patched_header = struct.pack(
                "<4sIIIIII36x",
                b"CHX1",
                written_samples,
                args.height,
                args.width,
                channels,
                num_classes,
                record_size
            )
            f_out.write(patched_header)

    if written_samples == 0 or (args.strict and skipped_samples > 0):
        print(f"Error: Packing failed (written={written_samples}, skipped={skipped_samples}, strict={args.strict}).")
        if os.path.exists(args.output):
            os.remove(args.output)
        sys.exit(1)

    elapsed = time.time() - start_time
    actual_file_size = os.path.getsize(args.output)
    throughput_samples = written_samples / max(0.001, elapsed)
    throughput_mb = (actual_file_size / (1024 * 1024)) / max(0.001, elapsed)

    print("\n" + "=" * 70)
    print("Packing Completed Successfully!")
    print(f"Output File:         {args.output}")
    print(f"Written Samples:     {written_samples:,} (Skipped: {skipped_samples:,})")
    print(f"Actual File Size:    {actual_file_size / (1024**3):.3f} GiB ({actual_file_size:,} bytes)")
    print(f"Total Time:          {elapsed:.2f} seconds")
    print(f"Average Throughput:  {throughput_samples:.1f} images/s ({throughput_mb:.2f} MB/s)")
    print("=" * 70)

if __name__ == "__main__":
    main()
