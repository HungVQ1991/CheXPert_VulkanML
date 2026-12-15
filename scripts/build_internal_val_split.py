#!/usr/bin/env python3
"""
Create a patient-disjoint internal validation split (near tail N - 4000)
by losslessly slicing pre-packed records from chexpert_train_320x320.bin
and chexpert_masks_80x80.bin.
"""

import csv
import os
import re
import struct
import sys

ROOT = r"D:\Not Python Projects\CheXpert"
CSV_PATH = os.path.join(ROOT, "data", "chexpert-mini", "train.csv")
TRAIN_BIN = os.path.join(ROOT, "data", "chexpert_train_320x320.bin")
MASK_BIN = os.path.join(ROOT, "data", "chexpert_masks_80x80.bin")
OUT_VAL_BIN = os.path.join(ROOT, "data", "chexpert_val_internal_320x320.bin")
OUT_MASK_BIN = os.path.join(ROOT, "data", "chexpert_val_internal_masks_80x80.bin")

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
    "Support Devices",
]
CHEX10_INDICES = [1, 2, 4, 3, 5, 6, 8, 9, 10, 13]
CHEX10_NAMES = [
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Lesion",
    "Airspace Opacity",
    "Edema",
    "Consolidation",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Support Devices",
]


def load_frontal_rows():
    rows = []
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("Frontal/Lateral", "").strip().lower() != "frontal":
                continue
            m = re.search(r"(patient\d+)", r["Path"])
            if not m:
                raise RuntimeError(f"Could not extract patient_id from path: {r['Path']}")
            pid = m.group(1)
            labels = []
            for col in CHEXPERT_CLASSES:
                raw = (r.get(col) or "").strip()
                labels.append(float(raw) if raw != "" else 0.0)
            rows.append((pid, labels))
    return rows


def main():
    rows = load_frontal_rows()
    total_csv = len(rows)
    if total_csv == 0:
        raise RuntimeError("No Frontal rows loaded from train.csv")

    cut = max(1, total_csv - 4000)
    while cut > 0 and rows[cut][0] == rows[cut - 1][0]:
        cut -= 1

    train_pids = {pid for pid, _ in rows[:cut]}
    val_pids = {pid for pid, _ in rows[cut:]}
    overlap = train_pids & val_pids
    assert not overlap, f"Patient overlap detected: {overlap}"

    val_count = total_csv - cut
    first_pid = rows[cut][0]
    last_pid = rows[-1][0]

    with open(TRAIN_BIN, "rb") as f_train:
        train_hdr = f_train.read(64)
        magic, total_bin, h, w, ch, ncls, rec_sz = struct.unpack("<4sIIIIII", train_hdr[:28])
        assert magic == b"CHX1", f"Unexpected train bin magic: {magic}"
        assert total_bin == total_csv, f"Train bin count {total_bin} != CSV {total_csv}"
        assert ncls == 14 and rec_sz == 8 + 14 * 4 + h * w * ch

        for rel_idx, src_idx in [(0, cut), (val_count - 1, total_csv - 1)]:
            f_train.seek(64 + src_idx * rec_sz)
            rec = f_train.read(rec_sz)
            bin_lbls = struct.unpack("<14f", rec[8:64])
            csv_lbls = rows[src_idx][1]
            for k in range(14):
                if abs(bin_lbls[k] - csv_lbls[k]) > 1e-6:
                    raise RuntimeError(
                        f"CSV/bin label mismatch at sample {src_idx} class {k}: bin={bin_lbls[k]} csv={csv_lbls[k]}"
                    )

        new_train_hdr = struct.pack("<4sIIIIII", b"CHX1", val_count, h, w, ch, ncls, rec_sz) + train_hdr[28:]
        f_train.seek(64 + cut * rec_sz)
        with open(OUT_VAL_BIN, "wb") as f_out:
            f_out.write(new_train_hdr)
            remaining = val_count * rec_sz
            chunk_sz = 16 * 1024 * 1024
            while remaining > 0:
                buf = f_train.read(min(chunk_sz, remaining))
                if not buf:
                    raise RuntimeError("Unexpected EOF reading train bin")
                f_out.write(buf)
                remaining -= len(buf)

    with open(MASK_BIN, "rb") as f_mask:
        mask_hdr = f_mask.read(20)
        mmagic, mver, mtotal, mh, mw = struct.unpack("<4sIIII", mask_hdr)
        assert mmagic == b"CXMK" and mver == 1, f"Unexpected mask header: {(mmagic, mver)}"
        assert mtotal == total_csv, f"Mask count {mtotal} != CSV {total_csv}"
        mrec = mh * mw
        new_mask_hdr = struct.pack("<4sIIII", b"CXMK", mver, val_count, mh, mw)
        f_mask.seek(20 + cut * mrec)
        with open(OUT_MASK_BIN, "wb") as f_mout:
            f_mout.write(new_mask_hdr)
            remaining = val_count * mrec
            chunk_sz = 16 * 1024 * 1024
            while remaining > 0:
                buf = f_mask.read(min(chunk_sz, remaining))
                if not buf:
                    raise RuntimeError("Unexpected EOF reading mask cache")
                f_mout.write(buf)
                remaining -= len(buf)

    print(
        f"Created patient-disjoint split: cut={cut} (safe --max-train-samples {cut}), "
        f"val_internal={val_count}, first_pid={first_pid}, last_pid={last_pid}"
    )
    print(f"  Val bin : {OUT_VAL_BIN} ({os.path.getsize(OUT_VAL_BIN)} bytes)")
    print(f"  Mask bin: {OUT_MASK_BIN} ({os.path.getsize(OUT_MASK_BIN)} bytes)")
    print("Per-class positives (y == 1.0) in internal val split:")
    for j, cidx in enumerate(CHEX10_INDICES):
        pos = sum(1 for _, l in rows[cut:] if l[cidx] == 1.0)
        print(f"  [{j+1:2d}] {CHEX10_NAMES[j]:27s}: {pos:4d} ({100.0 * pos / val_count:5.2f}%)")


if __name__ == "__main__":
    main()
