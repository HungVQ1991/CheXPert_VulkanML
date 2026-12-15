#!/usr/bin/env python3
"""
Đóng gói bộ dữ liệu phân vùng phổi (chest-segmentation) thành tệp nhị phân chuẩn hóa 320x320.
Nguồn dữ liệu:
  - data/chest-segmentation/Darwin (6,106 mẫu)
  - data/chest-segmentation/Shenzhen (566 mẫu)
  - data/chest-segmentation/Montgomery (138 mẫu)
Tổng cộng: 6,810 cặp (Ảnh X-quang, Mặt nạ phổi)

Đầu ra nhị phân:
  - data/chest-segment/chest_seg_320x320.bin
  - (Tùy chọn) data/chest-segment/chest_seg_320x320.idx

Cấu trúc Binary Header (64 bytes):
  magic:          b"LUNG" (4 bytes)
  total_samples:  uint32 (4 bytes)
  image_height:   uint32 = 320 (4 bytes)
  image_width:    uint32 = 320 (4 bytes)
  channels:       uint32 = 1 (4 bytes)
  record_size:    uint32 = 8 + 320*320 + 320*320 (4 bytes)
  reserved:       bytes 40 bytes (đệm căn chỉnh zeros)

Mỗi bản ghi (Record) gồm:
  orig_height:    uint32 (4 bytes)
  orig_width:     uint32 (4 bytes)
  image_bytes:    uint8[320 * 320] (320*320 bytes, thang độ xám 0..255)
  mask_bytes:     uint8[320 * 320] (320*320 bytes, nhị phân 0 hoặc 1)
"""

import os
import sys
import glob
import struct
import numpy as np
import cv2
from tqdm import tqdm

def collect_samples(chest_seg_root: str, qata_root: str = None):
    """Thu thập toàn bộ các cặp ảnh và mặt nạ tương ứng từ chest-segmentation và QaTa-COV19."""
    subsets = ["Darwin", "Shenzhen", "Montgomery"]
    samples = []

    if os.path.exists(chest_seg_root):
        for subset in subsets:
            img_dir = os.path.join(chest_seg_root, subset, "img")
            mask_dir = os.path.join(chest_seg_root, subset, "mask")

            if not os.path.exists(img_dir) or not os.path.exists(mask_dir):
                print(f"[CẢNH BÁO] Không tìm thấy thư mục {subset}, bỏ qua.")
                continue

            img_files = sorted(glob.glob(os.path.join(img_dir, "*.*")))
            count_found = 0

            for img_path in img_files:
                fname = os.path.basename(img_path)
                mask_path = os.path.join(mask_dir, fname)

                if not os.path.exists(mask_path):
                    base_name, _ = os.path.splitext(fname)
                    mask_path = os.path.join(mask_dir, base_name + ".png")

                if os.path.exists(mask_path):
                    samples.append((img_path, mask_path, subset))
                    count_found += 1
                else:
                    print(f"[CẢNH BÁO] Không tìm thấy mask cho: {img_path}")

            print(f"[{subset}] Đã tìm thấy {count_found} cặp mẫu hợp lệ.")
    else:
        print(f"[CẢNH BÁO] Không tìm thấy thư mục chest-segmentation: {chest_seg_root}")

    if qata_root and os.path.exists(qata_root):
        qata_subsets = [
            ("QaTa-v2-Train", os.path.join(qata_root, "QaTa-COV19-v2", "Train Set")),
            ("QaTa-v2-Test", os.path.join(qata_root, "QaTa-COV19-v2", "Test Set"))
        ]

        for q_name, q_dir in qata_subsets:
            img_dir = os.path.join(q_dir, "Images")
            mask_dir = os.path.join(q_dir, "Ground-truths")

            if not os.path.exists(img_dir) or not os.path.exists(mask_dir):
                print(f"[CẢNH BÁO] Không tìm thấy thư mục {q_name}: {q_dir}")
                continue

            img_files = sorted(glob.glob(os.path.join(img_dir, "*.*")))
            count_found = 0

            for img_path in img_files:
                fname = os.path.basename(img_path)
                base_name, _ = os.path.splitext(fname)
                mask_path = os.path.join(mask_dir, f"mask_{base_name}.png")

                if not os.path.exists(mask_path):
                    mask_path = os.path.join(mask_dir, fname)

                if os.path.exists(mask_path):
                    samples.append((img_path, mask_path, q_name))
                    count_found += 1
                else:
                    print(f"[CẢNH BÁO] Không tìm thấy mask cho: {img_path}")

            print(f"[{q_name}] Đã tìm thấy {count_found} cặp mẫu hợp lệ.")

    return samples

def process_and_pack(chest_seg_root: str, qata_root: str, output_bin: str, target_size: int = 320):
    samples = collect_samples(chest_seg_root, qata_root)
    total_samples = len(samples)

    if total_samples == 0:
        print("[LỖI] Không tìm thấy mẫu dữ liệu nào để đóng gói!")
        return

    print(f"\nTổng số mẫu hợp lệ cần đóng gói: {total_samples}")
    os.makedirs(os.path.dirname(output_bin), exist_ok=True)

    header_magic = b"LUNG"
    channels = 1
    record_size = 8 + target_size * target_size + target_size * target_size

    header_bytes = struct.pack(
        "<4sIIIII40s",
        header_magic,
        total_samples,
        target_size,
        target_size,
        channels,
        record_size,
        b"\x00" * 40
    )

    print(f"Đang ghi dữ liệu vào tệp nhị phân: {output_bin}...")
    with open(output_bin, "wb") as f_out:
        f_out.write(header_bytes)

        for img_path, mask_path, subset in tqdm(samples, desc="Đóng gói"):
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise RuntimeError(f"Không thể đọc ảnh: {img_path}")

            orig_h, orig_w = img.shape[:2]

            mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
            if mask is None:
                raise RuntimeError(f"Không thể đọc mask: {mask_path}")

            if len(mask.shape) == 3:
                if mask.shape[2] >= 4:
                    mask = mask[:, :, 3]
                else:
                    mask = mask[:, :, 0]

            img_resized = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)

            mask_resized = cv2.resize(mask, (target_size, target_size), interpolation=cv2.INTER_NEAREST)

            mask_binary = (mask_resized >= 128).astype(np.uint8)

            meta_bytes = struct.pack("<II", orig_h, orig_w)
            img_raw = img_resized.tobytes()
            mask_raw = mask_binary.tobytes()

            f_out.write(meta_bytes)
            f_out.write(img_raw)
            f_out.write(mask_raw)

    file_size_mb = os.path.getsize(output_bin) / (1024 * 1024)
    print(f"\n[THÀNH CÔNG] Đã đóng gói xong {total_samples} mẫu vào '{output_bin}'.")
    print(f"Dung lượng tệp đầu ra: {file_size_mb:.2f} MB")

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    chest_seg_root = os.path.join(current_dir, "data", "chest-segmentation")
    qata_root = os.path.join(current_dir, "data", "QaTa-COV19")
    out_file = os.path.join(current_dir, "data", "chest-segment", "chest_seg_320x320.bin")

    if not os.path.exists(chest_seg_root):
        chest_seg_root = "data/chest-segmentation"
    if not os.path.exists(qata_root):
        qata_root = "data/QaTa-COV19"
    out_file = "data/chest-segment/chest_seg_320x320.bin"

    print(f"Chest-segmentation root: {chest_seg_root}")
    print(f"QaTa-COV19 root:         {qata_root}")
    print(f"Target binary:           {out_file}")
    process_and_pack(chest_seg_root, qata_root, out_file, target_size=320)
