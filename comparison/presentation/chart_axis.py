"""Set the native log scale and annotate the two existing PowerPoint workbooks."""
from io import BytesIO
import re
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from lxml import etree as ET
from openpyxl import load_workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

C = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"


def edit_workbook(raw):
    wb = load_workbook(BytesIO(raw))
    ws = wb.active
    n = ws.max_row
    assert n in (4, 7)
    for col in range(1, ws.max_column + 1):
        ws.column_dimensions[get_column_letter(col)].width = 24
    info = wb.create_sheet("来源")
    info.column_dimensions["A"].width = 100
    info.append(["SuperMimic R1 · d197204cf3a09620a0fc2f587b8ad321ddc10f24"])
    if n == 7:
        info.append(["comparison/results/S4/seed2/matched/matched-method-summary.csv"])
        info.append(["wall 1200–7200 s, all_methods_observed_on_grid, normalized_return, seeds 0/1/2"])
        info.append(["A = PPO-Sim, B = PPO-WM-online, C = SuperMimic-online"])
    else:
        info.append(["comparison/results/S4/d-seed2/wm-prediction-error.csv"])
        info.append(["Arithmetic mean of normalized_mse for walk, run and sprint at 1, 7 and 32 steps."])
    for sheet in wb:
        for row in sheet:
            for cell in row:
                if cell.value is not None:
                    cell.font = Font(name="Noto Sans CJK SC", size=11)
                    if isinstance(cell.value, float):
                        cell.number_format = "0.000000"
    output = BytesIO()
    wb.save(output)
    # Retain full-precision literals across openpyxl's 16-digit XML serialization.
    x = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    tab = "xl/worksheets/sheet1.xml"
    with ZipFile(BytesIO(raw)) as archive:
        original = ET.fromstring(archive.read(tab))
    values = {c.get("r"): c.findtext(x+"v") for c in original.iter(x+"c") if c.get("t") == "n"}
    fixed = BytesIO()
    with ZipFile(output) as archive, ZipFile(fixed, "w", ZIP_DEFLATED) as package:
        for name in archive.namelist():
            content = archive.read(name)
            if name == tab:
                root = ET.fromstring(content)
                for cell in root.iter(x+"c"):
                    if cell.get("r") in values:
                        cell.find(x+"v").text = values[cell.get("r")]
                content = ET.tostring(root, encoding="UTF-8", xml_declaration=True)
            package.writestr(name, content)
    return fixed.getvalue()


charts = {}
with ZipFile(sys.argv[1]) as source, ZipFile(sys.argv[2], "w", ZIP_DEFLATED) as target:
    for name in source.namelist():
        body = source.read(name)
        if re.search(r"/charts/chart\d+\.xml$", name):
            root = ET.fromstring(body)
            count = len(root.findall(".//" + C + "ser"))
            charts[count] = name
            if count == 1:
                axis = root.find(".//" + C + "valAx")
                axis.find(C+"scaling").insert(0, ET.Element(C+"logBase", val="10"))
                # The 7-step label sits below its point, clear of both rising segments.
                labels = root.find(".//" + C + "dLbls")
                middle = ET.Element(C+"dLbl")
                ET.SubElement(middle, C+"idx", val="1")
                ET.SubElement(middle, C+"numFmt", formatCode="0.0000", sourceLinked="0")
                ET.SubElement(middle, C+"dLblPos", val="b")
                for flag in ("showLegendKey", "showVal", "showCatName", "showSerName", "showPercent", "showBubbleSize"):
                    ET.SubElement(middle, C+flag, val="1" if flag == "showVal" else "0")
                labels.insert(0, middle)
                crossing = axis.find(C+"crosses")
                if crossing is not None:
                    crossing.set("val", "min")
                body = ET.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)
        elif name.endswith(".xlsx"):
            body = edit_workbook(body)
        elif name == "docProps/core.xml":
            root = ET.fromstring(body)
            for key, content in [("title", "SuperMimic R0 与 R1 复现及对照实验"), ("creator", "SuperMimic R0/R1")]:
                node = root.find("{*}"+key)
                if node is not None:
                    node.text = content
            body = ET.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)
        target.writestr(name, body)
assert set(charts) == {1, 3}
