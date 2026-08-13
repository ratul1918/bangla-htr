"""
Complete Dataset Preparation & Line-Level HTR Conversion Pipeline for BN-HTRd Dataset.

Converts document-level BN-HTRd dataset into line-level HTR samples:
1. Loads full-page document images.
2. Parses line bounding box annotations (Pascal VOC XML & YOLO TXT).
3. Clamps bounding box coordinates to image boundaries.
4. Filters invalid bounding boxes.
5. Sorts lines in reading order (top-to-bottom, left-to-right).
6. Crops line images in parallel and saves them under data/processed/lines/.
7. Maps word-level and line-level ground-truth Bangla Unicode text.
8. Writes metadata CSVs: data/metadata/all_lines.csv & writer-independent train/val/test splits.
9. Exports detailed pipeline stats to outputs/preprocessing_report.json.
10. Generates 10 document bounding-box visualizations & a contact sheet with Bangla text labels in outputs/plots/.
"""

import os
import sys
import json
import re
import zipfile
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    RAW_DATA_DIR, BN_HTR_DATASET_DIR, GROUND_TRUTH_TEXTS_DIR,
    SEGMENTATION_IMAGES_DIR, LINES_DIR, WORDS_DIR,
    PROCESSED_DATA_DIR, METADATA_DIR, OUTPUTS_DIR, PLOTS_DIR
)

def parse_xlsx_universal(path: Path) -> dict:
    """Extracts Word ID -> Bangla Text mapping from a BN-HTRd Excel ground truth file."""
    word_map = {}
    if not path.exists():
        return word_map
    try:
        with zipfile.ZipFile(path, 'r') as z:
            sst = []
            if 'xl/sharedStrings.xml' in z.namelist():
                tree = ET.fromstring(z.read('xl/sharedStrings.xml'))
                for elem in tree.iter():
                    if elem.tag.endswith('t'):
                        sst.append(elem.text if elem.text is not None else '')
            sheet_files = [f for f in z.namelist() if f.startswith('xl/worksheets/sheet') and f.endswith('.xml')]
            for sfile in sheet_files:
                sheet_tree = ET.fromstring(z.read(sfile))
                ns = {'ns': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
                for row in sheet_tree.findall('.//ns:row', ns):
                    cells = row.findall('ns:c', ns)
                    row_vals = []
                    for cell in cells:
                        t = cell.get('t')
                        val_elem = cell.find('ns:v', ns)
                        val = val_elem.text if val_elem is not None else ''
                        if t == 's' and val.isdigit() and int(val) < len(sst):
                            val = sst[int(val)]
                        elif t == 'inlineStr':
                            is_elem = cell.find('ns:is', ns)
                            if is_elem is not None:
                                t_elem = is_elem.find('ns:t', ns)
                                if t_elem is not None and t_elem.text:
                                    val = t_elem.text
                        row_vals.append(val)
                    if len(row_vals) >= 2:
                        v1, v2 = str(row_vals[0]).strip(), str(row_vals[1]).strip()
                        id_pattern = re.compile(r'^\d+_\d+_\d+_\d+$')
                        if id_pattern.match(v1):
                            word_map[v1] = v2
                        elif id_pattern.match(v2):
                            word_map[v2] = v1
            if len(word_map) < 5 and sst:
                id_pattern = re.compile(r'^\d+_\d+_\d+_\d+$')
                for i in range(len(sst) - 1):
                    s1 = sst[i].strip()
                    s2 = sst[i+1].strip()
                    if id_pattern.match(s1) and not id_pattern.match(s2):
                        word_map[s1] = s2
                    elif id_pattern.match(s2) and not id_pattern.match(s1):
                        word_map[s2] = s1
    except Exception:
        pass
    return word_map

def parse_line_bounding_boxes(doc_img_path: Path, xml_path: Path, txt_path: Path, img_w: int, img_h: int) -> Tuple[List[Tuple[int, int, int, int]], int]:
    """
    Parses line bounding boxes from Pascal VOC XML or converts YOLO TXT normalized coordinates.
    Clamps coordinates to [0, img_w] and [0, img_h], and filters out invalid boxes.
    """
    boxes = []
    invalid_count = 0

    # 1. Try Pascal VOC XML
    if xml_path.exists():
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            for obj in root.findall('object'):
                name = obj.find('name').text if obj.find('name') is not None else ''
                if name == 'line':
                    bbox = obj.find('bndbox')
                    xmin = int(float(bbox.find('xmin').text))
                    ymin = int(float(bbox.find('ymin').text))
                    xmax = int(float(bbox.find('xmax').text))
                    ymax = int(float(bbox.find('ymax').text))

                    # Clamp
                    c_xmin = max(0, min(xmin, img_w))
                    c_ymin = max(0, min(ymin, img_h))
                    c_xmax = max(0, min(xmax, img_w))
                    c_ymax = max(0, min(ymax, img_h))

                    w = c_xmax - c_xmin
                    h = c_ymax - c_ymin

                    if w > 5 and h > 5:
                        boxes.append((c_xmin, c_ymin, c_xmax, c_ymax))
                    else:
                        invalid_count += 1
        except Exception:
            pass

    # 2. Fallback to YOLO TXT if XML gave no boxes
    if not boxes and txt_path.exists():
        try:
            lines = txt_path.read_text(encoding='utf-8', errors='ignore').strip().splitlines()
            for line in lines:
                parts = line.split()
                if len(parts) >= 5:
                    xc, yc, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    xmin = int((xc - bw / 2) * img_w)
                    ymin = int((yc - bh / 2) * img_h)
                    xmax = int((xc + bw / 2) * img_w)
                    ymax = int((yc + bh / 2) * img_h)

                    c_xmin = max(0, min(xmin, img_w))
                    c_ymin = max(0, min(ymin, img_h))
                    c_xmax = max(0, min(xmax, img_w))
                    c_ymax = max(0, min(ymax, img_h))

                    w = c_xmax - c_xmin
                    h = c_ymax - c_ymin

                    if w > 5 and h > 5:
                        boxes.append((c_xmin, c_ymin, c_xmax, c_ymax))
                    else:
                        invalid_count += 1
        except Exception:
            pass

    # 3. Sort boxes in reading order: top-to-bottom, left-to-right for close y-levels
    boxes.sort(key=lambda b: (b[1] // 15, b[0]))
    return boxes, invalid_count

def _save_crop_task(crop_data: Tuple[Path, Tuple[int, int, int, int], Path]):
    """Helper worker to crop and save line images in parallel threads."""
    doc_img_path, (xmin, ymin, xmax, ymax), save_path = crop_data
    try:
        with Image.open(doc_img_path) as img:
            crop_img = img.crop((xmin, ymin, xmax, ymax))
            crop_img.save(save_path)
    except Exception as e:
        print(f"Error saving crop {save_path}: {e}")

def run_dataset_conversion(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Runs the full dataset conversion pipeline."""
    lines_root = raw_dir / "BN-HTR_Dataset" / "Segmentation_Images" / "Lines"
    gt_root = raw_dir / "BN-HTR_Dataset" / "Recognition_Ground_Truth_Texts"
    words_root = raw_dir / "BN-HTR_Dataset" / "Segmentation_Images" / "Words"

    processed_lines_dir = PROCESSED_DATA_DIR / "lines"
    processed_lines_dir.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    num_source_documents = 0
    num_valid_lines = 0
    num_invalid_lines = 0
    num_missing_annotations = 0
    num_missing_texts = 0
    writers_set = set()
    line_widths = []
    line_heights = []

    doc_visualizations_pool = []
    crop_tasks = []

    writer_folders = sorted([d for d in lines_root.iterdir() if d.is_dir()]) if lines_root.exists() else []

    print(f"Starting fast dataset conversion across {len(writer_folders)} writer directories...")

    for w_folder in writer_folders:
        writer_id = w_folder.name
        writers_set.add(writer_id)
        w_map = parse_xlsx_universal(gt_root / writer_id / f"{writer_id}.xlsx")

        doc_images = [f for f in w_folder.iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png'] and f.is_file()]
        doc_images.sort(key=lambda f: f.name)

        for doc_img_path in doc_images:
            num_source_documents += 1
            doc_stem = doc_img_path.stem
            xml_path = w_folder / f"{doc_stem}.xml"
            txt_path = w_folder / f"{doc_stem}.txt"

            if not xml_path.exists() and not txt_path.exists():
                num_missing_annotations += 1
                continue

            try:
                with Image.open(doc_img_path) as img:
                    img_w, img_h = img.size
            except Exception as e:
                print(f"Error opening image {doc_img_path}: {e}")
                num_invalid_lines += 1
                continue

            boxes, invalid_count = parse_line_bounding_boxes(doc_img_path, xml_path, txt_path, img_w, img_h)
            num_invalid_lines += invalid_count

            if not boxes:
                num_missing_annotations += 1
                continue

            doc_visualizations_pool.append({
                "doc_img_path": doc_img_path,
                "writer_id": writer_id,
                "doc_id": doc_stem,
                "boxes": boxes
            })

            for idx, (xmin, ymin, xmax, ymax) in enumerate(boxes):
                line_stem = f"{doc_stem}_{idx+1}"
                bbox_w = xmax - xmin
                bbox_h = ymax - ymin

                line_widths.append(bbox_w)
                line_heights.append(bbox_h)

                line_filename = f"line_{len(records)+1:06d}.png"
                save_path = processed_lines_dir / line_filename

                crop_tasks.append((doc_img_path, (xmin, ymin, xmax, ymax), save_path))

                # Reconstruct GT text from word subfolder
                word_subfolder = words_root / writer_id / doc_stem / line_stem
                text = ""
                if word_subfolder.exists():
                    w_imgs = [f for f in word_subfolder.iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
                    w_imgs.sort(key=lambda f: int(f.stem.split('_')[-1]) if len(f.stem.split('_')) >= 4 and f.stem.split('_')[-1].isdigit() else 0)
                    words = [w_map.get(f.stem, '') for f in w_imgs]
                    words = [w for w in words if w and w != 'Word' and not w.startswith(doc_stem)]
                    text = " ".join(words).strip()

                if not text:
                    num_missing_texts += 1

                num_valid_lines += 1

                records.append({
                    "image_path": str(save_path.relative_to(PROJECT_ROOT)),
                    "text": text,
                    "writer_id": f"writer_{writer_id}",
                    "document_id": f"document_{doc_stem}",
                    "line_id": f"line_{idx+1:03d}",
                    "original_image": str(doc_img_path.relative_to(raw_dir)),
                    "bbox_x": xmin,
                    "bbox_y": ymin,
                    "bbox_width": bbox_w,
                    "bbox_height": bbox_h
                })

    print(f"Cropping {len(crop_tasks)} line images in parallel using ThreadPoolExecutor...")
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(_save_crop_task, crop_tasks))

    df = pd.DataFrame(records)
    csv_file = METADATA_DIR / "all_lines.csv"
    df.to_csv(csv_file, index=False, encoding='utf-8')
    print(f"Saved master metadata CSV ({len(df)} lines) to {csv_file}")

    # Generate Writer-Independent Train/Val/Test Splits (80-10-10)
    writers_list = sorted(list(writers_set))
    random.seed(42)
    random.shuffle(writers_list)
    n_writers = len(writers_list)
    n_train = int(n_writers * 0.8)
    n_val = int(n_writers * 0.1)

    train_w = set(writers_list[:n_train])
    val_w = set(writers_list[n_train:n_train+n_val])
    test_w = set(writers_list[n_train+n_val:])

    train_df = df[df['writer_id'].isin([f"writer_{w}" for w in train_w])].copy()
    val_df = df[df['writer_id'].isin([f"writer_{w}" for w in val_w])].copy()
    test_df = df[df['writer_id'].isin([f"writer_{w}" for w in test_w])].copy()

    (PROCESSED_DATA_DIR / "train").mkdir(parents=True, exist_ok=True)
    (PROCESSED_DATA_DIR / "val").mkdir(parents=True, exist_ok=True)
    (PROCESSED_DATA_DIR / "test").mkdir(parents=True, exist_ok=True)

    train_df.to_csv(PROCESSED_DATA_DIR / "train" / "train_metadata.csv", index=False, encoding='utf-8')
    val_df.to_csv(PROCESSED_DATA_DIR / "val" / "val_metadata.csv", index=False, encoding='utf-8')
    test_df.to_csv(PROCESSED_DATA_DIR / "test" / "test_metadata.csv", index=False, encoding='utf-8')

    # Save Preprocessing Report JSON
    report = {
        "number_of_source_documents": num_source_documents,
        "number_of_valid_lines": num_valid_lines,
        "number_of_invalid_lines": num_invalid_lines,
        "number_of_missing_annotations": num_missing_annotations,
        "number_of_missing_texts": num_missing_texts,
        "number_of_writers": len(writers_set),
        "average_line_width": float(np.mean(line_widths)) if line_widths else 0.0,
        "average_line_height": float(np.mean(line_heights)) if line_heights else 0.0,
        "minimum_line_width": int(np.min(line_widths)) if line_widths else 0,
        "maximum_line_width": int(np.max(line_widths)) if line_widths else 0,
        "minimum_line_height": int(np.min(line_heights)) if line_heights else 0,
        "maximum_line_height": int(np.max(line_heights)) if line_heights else 0
    }

    report_path = OUTPUTS_DIR / "preprocessing_report.json"
    with open(report_path, "w", encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved preprocessing summary report to {report_path}")

    # Generate Visualizations
    generate_visualizations(doc_visualizations_pool, df)

    return df

def generate_visualizations(doc_pool: List[dict], df: pd.DataFrame):
    """
    Renders bounding box annotations on 10 random document pages and builds a contact sheet.
    """
    font_path = "/System/Library/Fonts/Supplemental/Bangla MN.ttc"
    if not Path(font_path).exists():
        font_path = "/System/Library/Fonts/KohinoorBangla.ttc"

    try:
        font_label = ImageFont.truetype(font_path, 22)
        font_text = ImageFont.truetype(font_path, 24)
        font_title = ImageFont.truetype(font_path, 28)
    except Exception:
        font_label = font_text = font_title = ImageFont.load_default()

    # 1. 10 Random Document Page Bounding Box Plots
    random.seed(42)
    selected_docs = random.sample(doc_pool, min(10, len(doc_pool)))

    for idx, item in enumerate(selected_docs, 1):
        doc_img = Image.open(item["doc_img_path"]).convert("RGB")
        draw = ImageDraw.Draw(doc_img)

        for line_idx, (xmin, ymin, xmax, ymax) in enumerate(item["boxes"], 1):
            draw.rectangle([xmin, ymin, xmax, ymax], outline="red", width=4)
            label = f"L{line_idx}"
            draw.rectangle([xmin, max(0, ymin - 30), xmin + 60, ymin], fill="red")
            draw.text((xmin + 5, max(0, ymin - 28)), label, fill="white", font=font_label)

        save_path = PLOTS_DIR / f"document_bbox_{idx:02d}.png"
        doc_img.save(save_path)

    print(f"Generated 10 document bounding box plots in {PLOTS_DIR}")

    # 2. Contact Sheet of Cropped Line Images with Bangla Ground-Truth Text
    non_empty_samples = df[df['text'].str.strip() != ''].head(10)
    if not non_empty_samples.empty:
        item_heights = 140
        canvas_w = 1200
        canvas_h = item_heights * len(non_empty_samples) + 60

        contact_sheet = Image.new("RGB", (canvas_w, canvas_h), color=(245, 247, 250))
        draw_cs = ImageDraw.Draw(contact_sheet)
        draw_cs.text((20, 15), "Bangla HTR Cropped Line Images & Ground-Truth Text Contact Sheet", fill=(20, 30, 55), font=font_title)

        y_offset = 60
        for i, (_, row) in enumerate(non_empty_samples.iterrows()):
            crop_path = PROJECT_ROOT / row['image_path']
            if crop_path.exists():
                crop_img = Image.open(crop_path).convert("RGB")
                w, h = crop_img.size
                scale = min(500.0 / w, 60.0 / h)
                new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
                crop_resized = crop_img.resize((new_w, new_h), Image.Resampling.BILINEAR)

                contact_sheet.paste(crop_resized, (30, y_offset))

                gt_text = row['text']
                line_info = f"ID: {row['line_id']} | Writer: {row['writer_id']}"

                draw_cs.text((560, y_offset), line_info, fill=(100, 110, 130), font=font_label)
                draw_cs.text((560, y_offset + 30), f"GT: {gt_text}", fill=(10, 120, 40), font=font_text)
                draw_cs.line([(20, y_offset + 130), (canvas_w - 20, y_offset + 130)], fill=(210, 215, 225), width=1)

            y_offset += item_heights

        cs_save_path = PLOTS_DIR / "contact_sheet.png"
        contact_sheet.save(cs_save_path)
        print(f"Generated contact sheet at {cs_save_path}")

if __name__ == "__main__":
    run_dataset_conversion()
