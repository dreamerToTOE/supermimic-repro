"""Check the delivered pair against the pinned CSVs, including notes and native data."""
from io import BytesIO
import math
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

from lxml import etree as ET
from openpyxl import load_workbook
from evidence import data


def numbers_equal(xs, ys):
    assert len(xs) == len(ys)
    for x, y in zip(xs, ys):
        assert math.isclose(float(x), float(y), rel_tol=1e-13), (x, y)


def get_text(root):
    return "".join(node.text or "" for node in root.iter("{*}t"))


folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
base = folder / "SuperMimic-R0-R1"
evidence = data()
expected = [[m["wall"] for m in evidence["online"]], [evidence["errors"]]]
required = [
    ["29个执行关节", "0.797678", "RTX4090", "256个物理并行环境", "32步", "LAFAN1"],
    ["0.825997", "40/40", "8.75", "12.43", "0.777842", "3,072万步", "PPO-WM-online"],
    ["3.94", "1,000轮", "0/3", "Transformer", "AWM", "0.6432", "0.1633"],
]
for m in evidence["online"]:
    required[1].extend([f'{m["physical"]:.4f}', f'{m["wall"][-1]:.4f}', f'{m["complete"] / 120:.2%}'])
for measure, precision in [("wm", 4), ("phys", 6), ("errors", 4)]:
    required[2].extend(f"{x:.{precision}f}" for x in evidence[measure])

with ZipFile(base.with_suffix(".pptx")) as z:
    assert z.testzip() is None
    assert len([n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+.xml", n)]) == 3
    size = ET.fromstring(z.read("ppt/presentation.xml")).find("{*}sldSz")
    assert (size.get("cx"), size.get("cy")) == ("12192000", "6858000")
    for i in range(1, 4):
        page = ET.fromstring(z.read(f"ppt/slides/slide{i}.xml"))
        assert len(page.findall(".//{*}cxnSp")) == (7 if i == 1 else 0)
        assert len(page.findall(".//{*}tbl")) == (0 if i == 1 else 1)
        assert len(page.findall(".//{*}chart")) == (0 if i == 1 else 1)
        notes = ET.fromstring(z.read(f"ppt/notesSlides/notesSlide{i}.xml"))
        lines = notes.findall(".//{*}p")
        content = [get_text(p) for p in lines]
        divider = content.index("Sources")
        assert content[0] == "Notes" and content[divider-2:divider] == ["", ""]
        assert divider >= 6 and len(content) >= divider + 3
        for j, (paragraph, text) in enumerate(zip(lines, content)):
            if j in (0, divider):
                assert paragraph.find(".//{*}rPr").get("b") == "1"
            elif text:
                assert paragraph.find(".//{*}buChar") is not None
    books = sorted(n for n in z.namelist() if n.endswith(".xlsx"))
    charts = sorted(n for n in z.namelist() if re.search(r"/charts/chart\d+.xml$", n))
    assert len(books) == len(charts) == 2
    for i, (book, chart) in enumerate(zip(books, charts)):
        ws = load_workbook(BytesIO(z.read(book)), data_only=True)
        assert evidence["rev"] in ws["来源"]["A1"].value
        xml = ET.fromstring(z.read(chart))
        series = xml.findall(".//{*}ser")
        assert len(series) == len(expected[i])
        if i == 1:
            assert xml.find(".//{*}valAx/{*}scaling/{*}logBase").get("val") == "10"
        for j, (ser, raw) in enumerate(zip(series, expected[i])):
            numbers_equal([pt.text for pt in ser.findall(".//{*}val//{*}pt/{*}v")], raw)
            numbers_equal([ws.active.cell(k+2, 2*j+2).value for k in range(len(raw))], raw)

pdf = base.with_suffix(".pdf")
pages = subprocess.check_output(["/usr/bin/pdftotext", "-layout", pdf, "-"]).decode().strip().split("\f")
assert len(pages) == 3
for i, page in enumerate(pages):
    compact = re.sub(r"\s", "", page)
    assert "�" not in compact
    for token in required[i]:
        assert token in compact, (i+1, token)
bounds = ET.fromstring(subprocess.check_output(["/usr/bin/pdftotext", "-bbox", pdf, "-"]))
for page in bounds.iter("{*}page"):
    width, height = float(page.get("width")), float(page.get("height"))
    assert abs(width / height - 16/9) < 0.001
    for word in page.iter("{*}word"):
        assert 0 <= float(word.get("xMin")) < float(word.get("xMax")) <= width
        assert 0 <= float(word.get("yMin")) < float(word.get("yMax")) <= height
print("PASS: three 16:9 slides, speaker notes, seven connectors, two native tables, "
      "two native charts, both workbooks, pinned values and three PDF pages.")
