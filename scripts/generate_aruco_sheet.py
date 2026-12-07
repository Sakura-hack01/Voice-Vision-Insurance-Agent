"""Generate a printable 10x10 cm ArUco DICT_4X4_50 calibration target PNG and PDF."""

from __future__ import annotations

from pathlib import Path
import cv2
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas


def generate_aruco_sheet(out_dir: Path, marker_id: int = 0, size_cm: float = 10.0) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_px = 600
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, marker_px)
    bordered = cv2.copyMakeBorder(marker, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    png_path = out_dir / f"aruco_id{marker_id}_{size_cm:g}cm.png"
    cv2.imwrite(str(png_path), bordered)

    pdf_path = out_dir / f"aruco_id{marker_id}_{size_cm:g}cm_A4.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=A4)
    page_w, page_h = A4
    # Place exact 10x10 cm square centered on A4 (print at 100% / Actual Size)
    side = size_cm * cm
    x0 = (page_w - side) / 2.0
    y0 = (page_h - side) / 2.0
    c.drawImage(str(png_path), x0, y0, width=side, height=side)
    c.setFont("Courier-Bold", 11)
    c.drawCentredString(page_w / 2.0, y0 - 0.8 * cm, f"RISD CALIBRATION TARGET · ARUCO DICT_4X4_50 ID {marker_id} · {size_cm:g} x {size_cm:g} CM")
    c.setFont("Helvetica", 9)
    c.drawCentredString(page_w / 2.0, y0 - 1.4 * cm, "Print at 100% scale (Do NOT 'Scale to Fit') and place on Shelf 1 during sweep.")
    c.showPage()
    c.save()
    return png_path, pdf_path


if __name__ == "__main__":
    p_png, p_pdf = generate_aruco_sheet(Path("data/calibration"))
    print(f"Generated:\n  {p_png}\n  {p_pdf}")
