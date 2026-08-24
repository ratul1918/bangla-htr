import zipfile
from pathlib import Path

from src.data.ground_truth import find_writer_workbook, parse_xlsx_word_map


def _write_workbook(path: Path, duplicate: bool = False) -> None:
    shared_strings = """<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <si><r><t>ক</t></r><r><t>থা</t></r></si>
  <si><t>1_1_1_1</t></si>
</sst>"""
    duplicate_row = """
<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2" t="inlineStr"><is><t>ভুল</t></is></c></row>
""" if duplicate else ""
    sheet = f"""<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="s"><v>1</v></c><c r="B1" t="s"><v>0</v></c></row>
    {duplicate_row}
  </sheetData>
</worksheet>"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/sharedStrings.xml", shared_strings)
        archive.writestr("xl/worksheets/sheet1.xml", sheet)


def test_rich_text_runs_form_one_shared_string(tmp_path: Path):
    path = tmp_path / "1.xlsx"
    _write_workbook(path)

    result = parse_xlsx_word_map(path)

    assert result.word_map == {"1_1_1_1": "কথা"}
    assert result.conflicts == {}


def test_conflicting_duplicate_is_reported_and_first_value_is_preserved(tmp_path: Path):
    path = tmp_path / "1.xlsx"
    _write_workbook(path, duplicate=True)

    result = parse_xlsx_word_map(path)

    assert result.word_map["1_1_1_1"] == "কথা"
    assert result.conflicts["1_1_1_1"] == ("কথা", "ভুল")


def test_nonstandard_single_workbook_name_is_discovered(tmp_path: Path):
    path = tmp_path / "60.xl.xlsx"
    _write_workbook(path)

    assert find_writer_workbook(tmp_path, "60") == path
