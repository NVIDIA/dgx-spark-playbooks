"""Rasterize the issued native drawing PDFs and present their numbered PNGs in Photos."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess

import desktop_windows

CODES = tuple(f"DW-{i:02d}" for i in range(1, 8)) + ("A-104",)
SCRIPT = Path(__file__).with_name("Export-DrawingReview.ps1")


def issued_codes(run):
    cad = json.loads((run/"cad-result.json").read_text(encoding="utf-8"))
    codes = tuple(cad.get("drawing_codes", CODES))
    if codes not in (CODES[:3], CODES[:4], CODES):
        raise ValueError("Unrecognized issued drawing set")
    return codes


def inspect(run):
    sheets = []
    for index, code in enumerate(issued_codes(run),1):
        pdf = (run if code=="A-104" else run/"drawings_live_01")/(code+".pdf")
        png = run/"drawing-review"/f"{index:02d} - {code}.png"
        source = pdf.read_bytes()
        data = png.read_bytes()
        if not source.startswith(b"%PDF-") or b"%%EOF" not in source[-1024:]:
            raise ValueError(f"Incomplete PDF for {code}")
        if data[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" or data[-8:-4]!=b"IEND":
            raise ValueError(f"Incomplete PNG for {code}")
        width,height = struct.unpack(">II",data[16:24])
        if width<1600 or not 1.40<width/height<1.43:
            raise ValueError(f"Unexpected review dimensions for {code}: {width} x {height}")
        sheets.append({"sheet":code,"pdf":pdf.relative_to(run).as_posix(),"png":png.relative_to(run).as_posix(),
                       "width":width,"height":height,"pdf_sha256":hashlib.sha256(source).hexdigest(),
                       "png_sha256":hashlib.sha256(data).hexdigest()})
    return sheets


def review(run,home,rect):
    command=["powershell.exe","-NoProfile","-NonInteractive","-File",str(SCRIPT),"-RunDirectory",str(run)]
    subprocess.run(command,check=True,timeout=150,creationflags=subprocess.CREATE_NO_WINDOW)
    sheets=inspect(run)
    paths=[run/sheet["png"] for sheet in sheets]
    def open_album():
        subprocess.run(command+["-OpenInPhotos"],check=True,timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
    receipt={"sheets":sheets,"displayed":False}
    try:
        desktop_windows.photos(paths[0],rect,owner=home/"photos-presenter.json",open_image=open_album,siblings=paths)
        receipt["displayed"]=True
    except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
        receipt["detail"]=str(exc)
    (run/"drawing-review.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    return receipt
