"""Issue three A2 TechDraw pages from the geometry built in this FreeCAD run."""
from contextlib import contextmanager
import json
from time import perf_counter

import FreeCAD as App
import FreeCADGui as Gui
from west_elevation import elevation_layers
from sheet_layout import ACCENT, INK, write_sheet


def wire_points(wire, axes):
    # The public BIM uses polygonal profiles and ruled faces. Keep their native vertices.
    points = [tuple(vertex.Point[i] for i in axes) for vertex in wire.OrderedVertexes]
    if wire.isClosed() and points[-1] != points[0]:
        points.append(points[0])
    return points


def section_paths(solids):
    normal = App.Vector(0, 1, 0)
    return [wire_points(wire, (0, 2)) for solid in solids for wire in solid.slice(normal, 0)]


def plan_layers(wires):
    return [([wire_points(wires[0], (0, 1))], INK),
            ([wire_points(wires[1], (0, 1))], ACCENT),
            ([wire_points(wire, (0, 1)) for wire in wires[2:]], "#63808a")]


def write_pdf(svg, pdf, title):
    # A template-backed page has a single vector source shared by its live view and PDF.
    from PySide6.QtCore import QMarginsF, QRectF
    from PySide6.QtGui import QPageLayout, QPageSize, QPainter, QPdfWriter
    from PySide6.QtSvg import QSvgRenderer

    renderer = QSvgRenderer(str(svg))
    if not renderer.isValid():
        raise ValueError("Invalid drawing SVG: " + svg.name)
    writer = QPdfWriter(str(pdf))
    writer.setTitle(title)
    writer.setCreator("AEC Lite contributors")
    writer.setResolution(254)  # Ten device units per millimetre.
    layout = QPageLayout(QPageSize(QPageSize.PageSizeId.A2), QPageLayout.Orientation.Landscape,
                         QMarginsF(0, 0, 0, 0), QPageLayout.Unit.Millimeter)
    if not writer.setPageLayout(layout):
        raise ValueError("Could not select A2 landscape for " + pdf.name)
    painter = QPainter()
    if not painter.begin(writer):
        raise OSError("Cannot create " + str(pdf))
    try:
        renderer.render(painter, QRectF(0, 0, writer.width(), writer.height()))
    finally:
        painter.end()


def issue(run, plans, slabs, cores, masses, glazing, profiles, stage):
    directory = run / "drawings_live_01"
    directory.mkdir()
    issued = []
    document = App.newDocument("DiyaraSheets")
    document.Label = "Diyara Towers | Coordination drawings"

    @contextmanager
    def measure(sheet, operation):
        started = perf_counter()
        try:
            yield
        finally:
            entry = dict(sheet=sheet, operation=operation, seconds=round(perf_counter()-started, 4))
            with (run/"drawing-timings.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(entry) + "\n")

    def export(code, title, panels):
        with measure(code, "svg_layout"):
            svg = write_sheet(directory, code, title, panels)
        with measure(code, "techdraw_page"):
            page = document.addObject("TechDraw::DrawPage", "Page")
            page.Label = code + " " + title
            template = document.addObject("TechDraw::DrawSVGTemplate", "Template")
            template.Template = str(svg)
            page.Template = template
            document.recompute([template, page])
            page.ViewObject.show()
            Gui.updateGui()
        with measure(code, "vector_pdf"):
            pdf = directory / (code + ".pdf")
            partial = pdf.with_suffix(".partial")
            write_pdf(svg, partial, page.Label)
            data = partial.read_bytes()
            if not data.startswith(b"%PDF-") or b"%%EOF" not in data[-1024:]:
                raise ValueError(code + " PDF export incomplete")
            partial.replace(pdf)
        issued.append(code)

    stage("Draw DW-01 Ground floor")
    with measure("DW-01", "bim_plan"):
        ground = plan_layers(plans["P1"])
    export("DW-01", "Ground floor and public arrival", [("Podium level 01", ground)])

    stage("Draw DW-02 West elevation")
    with measure("DW-02", "bim_projection"):
        exterior = elevation_layers(*profiles)
    export("DW-02", "West elevation", [("West elevation", exterior)])

    stage("Draw DW-03 Tower section")
    with measure("DW-03", "bim_section"):
        floors = section_paths(slabs)
        walls = section_paths(cores)
        curtain = section_paths(glazing)
        # Y=0 cuts both cores. Paper horizontal is world X and paper vertical is Z.
        silhouettes = [section_paths([mass]) for mass in masses]
        if not floors or not walls or not curtain or len(silhouettes) != 3 or not all(silhouettes):
            raise ValueError("Section must cut the podium, both tower masses, glazing, slabs and cores")
        outline = [line for paths in silhouettes for line in paths]
    export("DW-03", "Section through the shared podium",
           [("Section through both cores", [(floors, "#63808a"), (curtain, "#63808a"),
                                            (outline, INK), (walls, ACCENT)])])

    with measure("set", "native_document_save"):
        document.saveAs(str(directory / "Diyara_Tower_Drawings.FCStd"))
    return issued
