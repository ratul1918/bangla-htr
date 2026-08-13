"""
Dataset Inspection Script for BN-HTRd Dataset.
Recursively inspects the dataset folders, counts images & annotations,
identifies image/annotation formats, examines hierarchy relationships,
and outputs 5 real image -> annotation -> text examples.
"""

import os
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter, defaultdict

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    RAW_DATA_DIR, BN_HTR_DATASET_DIR, GROUND_TRUTH_TEXTS_DIR,
    SEGMENTATION_IMAGES_DIR, LINES_DIR, WORDS_DIR,
    AUTOMATIC_ANNOTATION_DIR, OUTPUTS_DIR
)

def parse_xlsx_word_map(xlsx_path: Path) -> dict:
    """Extracts Word ID -> Bangla Text mapping from a BN-HTRd Excel ground truth file."""
    word_map = {}
    if not xlsx_path.exists():
        return word_map
    try:
        with zipfile.ZipFile(xlsx_path, 'r') as z:
            sst = []
            if 'xl/sharedStrings.xml' in z.namelist():
                tree = ET.fromstring(z.read('xl/sharedStrings.xml'))
                for elem in tree.iter():
                    if elem.tag.endswith('t'):
                        sst.append(elem.text if elem.text is not None else '')
            if 'xl/worksheets/sheet1.xml' in z.namelist():
                sheet_tree = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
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
                        row_vals.append(val)
                    if len(row_vals) >= 2:
                        v1, v2 = str(row_vals[0]).strip(), str(row_vals[1]).strip()
                        if len(v1.split('_')) == 4:
                            word_map[v1] = v2
                        elif len(v2.split('_')) == 4:
                            word_map[v2] = v1
    except Exception:
        pass
    return word_map

def inspect_dataset(raw_dir: Path = RAW_DATA_DIR) -> str:
    lines_output = []
    def log(msg: str = ""):
        lines_output.append(msg)
        print(msg)

    log("==========================================================================")
    log("          BN-HTRd DATASET INSPECTION & VERIFICATION REPORT                ")
    log("==========================================================================")
    log(f"Dataset Location: {raw_dir}")
    if not raw_dir.exists():
        log(f"ERROR: Dataset directory does not exist at {raw_dir}")
        return "\n".join(lines_output)

    # 1. Folder structure discovery
    top_items = sorted(list(raw_dir.iterdir()))
    log("\n[1] Top-Level Folders Discovered:")
    for item in top_items:
        if item.is_dir():
            log(f"  - DIR : {item.name}")
        else:
            log(f"  - FILE: {item.name} ({item.stat().st_size} bytes)")

    # 2. BN-HTR_Dataset Inspection
    bn_dir = raw_dir / "BN-HTR_Dataset"
    log("\n[2] BN-HTR_Dataset Ground-Truth & Segmentation Breakdown:")
    
    gt_dir = bn_dir / "Recognition_Ground_Truth_Texts"
    writers_gt = sorted([d.name for d in gt_dir.iterdir() if d.is_dir()]) if gt_dir.exists() else []
    log(f"  - Manual Ground Truth Writer Folders: {len(writers_gt)} (IDs: {writers_gt[0]} to {writers_gt[-1]} if writers_gt else None)")
    
    lines_dir = bn_dir / "Segmentation_Images" / "Lines"
    words_dir = bn_dir / "Segmentation_Images" / "Words"

    # Count Document Page Images (in Lines/{writer}/)
    doc_page_images = []
    image_ext_counter = Counter()
    if lines_dir.exists():
        for root, dirs, files in os.walk(lines_dir):
            rel = Path(root).relative_to(lines_dir)
            if len(rel.parts) == 1: # Folder per writer e.g. Lines/1
                for f in files:
                    ext = Path(f).suffix.lower()
                    if ext in ['.jpg', '.jpeg', '.png'] and not f.startswith('.'):
                        doc_page_images.append(Path(root) / f)
                        image_ext_counter[ext] += 1

    log(f"  - Document Full-Page Images: {len(doc_page_images)}")
    log(f"  - Document Image Formats: {dict(image_ext_counter)}")

    # Count Cropped Lines & Words
    line_crop_images = []
    if lines_dir.exists():
        for root, dirs, files in os.walk(lines_dir):
            rel = Path(root).relative_to(lines_dir)
            if len(rel.parts) == 2: # Subfolder per document e.g. Lines/1/1_1
                for f in files:
                    if Path(f).suffix.lower() in ['.jpg', '.jpeg', '.png'] and not f.startswith('.'):
                        line_crop_images.append(Path(root) / f)

    word_crop_images = []
    if words_dir.exists():
        for root, dirs, files in os.walk(words_dir):
            rel = Path(root).relative_to(words_dir)
            if len(rel.parts) == 3: # Subfolder per line e.g. Words/1/1_1/1_1_1
                for f in files:
                    if Path(f).suffix.lower() in ['.jpg', '.jpeg', '.png'] and not f.startswith('.'):
                        word_crop_images.append(Path(root) / f)

    log(f"  - Cropped Line Images: {len(line_crop_images)}")
    log(f"  - Cropped Word Images: {len(word_crop_images)}")

    # Annotation File Counts
    line_xml_count = len(list(lines_dir.glob("*/*.xml"))) if lines_dir.exists() else 0
    line_txt_count = len(list(lines_dir.glob("*/*.txt"))) - len(list(lines_dir.glob("*/classes.txt"))) if lines_dir.exists() else 0
    word_xml_count = len(list(words_dir.glob("*/*/*.xml"))) if words_dir.exists() else 0
    word_txt_count = len(list(words_dir.glob("*/*/*.txt"))) if words_dir.exists() else 0

    log("\n[3] Annotation File Counts & Formats:")
    log(f"  - Line Bounding Box XML (Pascal VOC): {line_xml_count}")
    log(f"  - Line Bounding Box TXT (YOLO format): {line_txt_count}")
    log(f"  - Word Bounding Box XML (Pascal VOC): {word_xml_count}")
    log(f"  - Word Bounding Box TXT (YOLO format): {word_txt_count}")

    # Ground Truth Text Files
    gt_txt_count = len(list(gt_dir.glob("*/*.txt"))) if gt_dir.exists() else 0
    gt_xlsx_count = len(list(gt_dir.glob("*/*.xlsx"))) if gt_dir.exists() else 0
    gt_pdf_count = len(list(gt_dir.glob("*/*.pdf"))) if gt_dir.exists() else 0

    log("\n[4] Ground-Truth Text Formats:")
    log(f"  - Full-Text Transcription TXT Files: {gt_txt_count}")
    log(f"  - Word ID-to-Text Excel (.xlsx) Files: {gt_xlsx_count}")
    log(f"  - Original Article PDF Files: {gt_pdf_count}")

    # Automatic Annotation Folder
    auto_dir = raw_dir / "Automatic_Annotation"
    if auto_dir.exists():
        auto_writers = sorted([d.name for d in auto_dir.iterdir() if d.is_dir()])
        log(f"\n[5] Automatic_Annotation Subfolder:")
        log(f"  - Supplementary Writer Folders: {len(auto_writers)} (IDs: {auto_writers[0]} to {auto_writers[-1]} if auto_writers else None)")
        log("  - Description: Contains automatically segmented line/word images and YOLO label annotations for writers 151-237.")

    # 5 Real Examples
    log("\n[6] 5 Real Examples of Image -> Annotation -> Text Relationships:")
    examples_found = 0
    if lines_dir.exists():
        for writer_folder in sorted(lines_dir.iterdir()):
            if not writer_folder.is_dir():
                continue
            writer_id = writer_folder.name
            w_map = parse_xlsx_word_map(gt_dir / writer_id / f"{writer_id}.xlsx")
            
            # Find doc images
            for doc_img in sorted(writer_folder.iterdir()):
                if doc_img.suffix.lower() in ['.jpg', '.jpeg', '.png'] and doc_img.is_file():
                    doc_stem = doc_img.stem
                    line_xml = writer_folder / f"{doc_stem}.xml"
                    line_txt = writer_folder / f"{doc_stem}.txt"
                    line_subfolder = writer_folder / doc_stem

                    if line_subfolder.exists():
                        examples_found += 1
                        log(f"\n  --- Example #{examples_found} ---")
                        log(f"  Writer ID             : {writer_id}")
                        log(f"  Document Page Image   : {doc_img.relative_to(raw_dir)}")
                        log(f"  Line Pascal VOC XML   : {line_xml.relative_to(raw_dir) if line_xml.exists() else 'N/A'}")
                        log(f"  Line YOLO BBox TXT    : {line_txt.relative_to(raw_dir) if line_txt.exists() else 'N/A'}")

                        cropped_lines = sorted([f for f in line_subfolder.iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
                        if cropped_lines:
                            first_line = cropped_lines[0]
                            line_stem = first_line.stem
                            log(f"  Cropped Line Image    : {first_line.relative_to(raw_dir)}")

                            word_xml = words_dir / writer_id / doc_stem / f"{line_stem}.xml"
                            word_txt = words_dir / writer_id / doc_stem / f"{line_stem}.txt"
                            word_subfolder = words_dir / writer_id / doc_stem / line_stem
                            
                            log(f"  Word Pascal VOC XML   : {word_xml.relative_to(raw_dir) if word_xml.exists() else 'N/A'}")
                            log(f"  Word YOLO BBox TXT    : {word_txt.relative_to(raw_dir) if word_txt.exists() else 'N/A'}")

                            if word_subfolder.exists():
                                cropped_words = sorted([f for f in word_subfolder.iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
                                word_samples = []
                                for cw in cropped_words[:3]:
                                    txt_val = w_map.get(cw.stem, "N/A")
                                    word_samples.append(f"{cw.name} => '{txt_val}'")
                                log(f"  Cropped Word Samples  : {word_samples}")

                        if examples_found >= 5:
                            break
            if examples_found >= 5:
                break

    log("\n==========================================================================")
    log("                     END OF DATASET INSPECTION REPORT                     ")
    log("==========================================================================")

    # Save report to outputs directory
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    report_file = OUTPUTS_DIR / "dataset_inspection_report.txt"
    report_text = "\n".join(lines_output)
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\nSaved report to: {report_file}")
    return report_text

if __name__ == "__main__":
    inspect_dataset()
