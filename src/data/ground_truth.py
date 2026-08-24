"""Reliable BN-HTRd Excel ground-truth parsing.

The dataset workbooks store word IDs and transcriptions in XLSX shared
strings.  A shared-string index addresses one ``<si>`` record, which may in
turn contain several rich-text ``<t>`` runs.  Treating each run as a separate
entry shifts every later lookup and silently corrupts the labels.
"""

from __future__ import annotations

import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

WORD_ID_PATTERN = re.compile(r"^\d+_\d+_\d+_\d+$")
_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_NS = {"main": _MAIN_NS}


class GroundTruthParseError(ValueError):
    """Raised when a ground-truth workbook cannot be parsed safely."""


@dataclass(frozen=True)
class GroundTruthWorkbook:
    source: Path
    word_map: dict[str, str]
    conflicts: dict[str, tuple[str, ...]]


def find_writer_workbook(writer_directory: str | Path, writer_id: str) -> Path:
    """Locate the one XLSX workbook, including nonstandard dataset names."""
    directory = Path(writer_directory)
    preferred = directory / f"{writer_id}.xlsx"
    if preferred.is_file():
        return preferred
    candidates = sorted(directory.glob("*.xlsx"))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(f"No XLSX ground truth found in {directory}")
    raise GroundTruthParseError(
        f"Ambiguous XLSX ground truth in {directory}: "
        f"{[path.name for path in candidates]}"
    )


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    name = "xl/sharedStrings.xml"
    if name not in archive.namelist():
        return []
    root = ET.fromstring(archive.read(name))
    # One shared-string index corresponds to one <si>, not one nested <t>.
    return [
        "".join(node.text or "" for node in item.iter() if node.tag.endswith("}t"))
        for item in root.findall("main:si", _NS)
    ]


def _cell_value(cell: ET.Element, shared_strings: list[str]) -> str:
    cell_type = cell.get("t")
    if cell_type == "inlineStr":
        inline = cell.find("main:is", _NS)
        if inline is None:
            return ""
        return "".join(
            node.text or "" for node in inline.iter() if node.tag.endswith("}t")
        )
    value = cell.find("main:v", _NS)
    raw = value.text if value is not None and value.text is not None else ""
    if cell_type == "s":
        if not raw.isdigit() or int(raw) >= len(shared_strings):
            raise GroundTruthParseError(f"Invalid shared-string index {raw!r}")
        return shared_strings[int(raw)]
    return raw


def parse_xlsx_word_map(path: str | Path) -> GroundTruthWorkbook:
    """Parse word-ID mappings and report contradictory duplicate entries."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Ground-truth workbook does not exist: {source}")

    word_map: dict[str, str] = {}
    conflict_values: dict[str, set[str]] = {}
    try:
        with zipfile.ZipFile(source) as archive:
            shared_strings = _shared_strings(archive)
            sheet_names = sorted(
                name
                for name in archive.namelist()
                if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
            )
            if not sheet_names:
                raise GroundTruthParseError(f"No worksheets found in {source}")
            for sheet_name in sheet_names:
                sheet = ET.fromstring(archive.read(sheet_name))
                for row in sheet.findall(".//main:row", _NS):
                    cells: dict[str, str] = {}
                    for cell in row.findall("main:c", _NS):
                        reference = cell.get("r", "")
                        column = "".join(char for char in reference if char.isalpha())
                        cells[column] = _cell_value(cell, shared_strings).strip()
                    left, right = cells.get("A", ""), cells.get("B", "")
                    if WORD_ID_PATTERN.fullmatch(left):
                        word_id, transcription = left, right
                    elif WORD_ID_PATTERN.fullmatch(right):
                        word_id, transcription = right, left
                    else:
                        continue
                    transcription = unicodedata.normalize("NFC", transcription).strip()
                    previous = word_map.get(word_id)
                    if previous is None:
                        word_map[word_id] = transcription
                    elif previous != transcription:
                        conflict_values.setdefault(word_id, {previous}).add(transcription)
    except (ET.ParseError, KeyError, zipfile.BadZipFile) as error:
        raise GroundTruthParseError(f"Cannot parse {source}: {error}") from error

    if not word_map:
        raise GroundTruthParseError(f"No word-ID mappings found in {source}")
    conflicts = {
        word_id: tuple(sorted(values))
        for word_id, values in sorted(conflict_values.items())
    }
    return GroundTruthWorkbook(source, word_map, conflicts)
