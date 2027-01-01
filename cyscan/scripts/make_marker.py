"""Makes the CyScan marker: an A4 PDF to print at 100%, and a PNG to show on a screen instead.

Usage: python cyscan/scripts/make_marker.py OUTPUT_FOLDER [--size-cm 10]
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from cyscan.stages.geometry.marker import MARKER_DICTIONARY, MARKER_ID

MODULES = 6  # 4 data squares plus the black border on each side
A4_PT = (595.276, 841.890)


def marker_pdf(modules: np.ndarray, size_cm: float) -> bytes:
    side = size_cm / 2.54 * 72
    cell = side / MODULES
    left, bottom = (A4_PT[0] - side) / 2, (A4_PT[1] - side) / 2
    draw = [f"0 g {left:.4f} {bottom:.4f} {side:.4f} {side:.4f} re f", "1 g"]  # one black square, white cells on top
    for row, col in zip(*np.nonzero(modules)):
        draw.append(f"{left + col * cell:.4f} {bottom + side - (row + 1) * cell:.4f} {cell:.4f} {cell:.4f} re f")
    draw.append(f"0 g BT /F1 11 Tf {left:.1f} {bottom - 60:.1f} Td "
                f"(CyScan marker {MARKER_ID}: print at 100%. The black square must measure {size_cm:g} cm.) Tj ET")
    content = "\n".join(draw).encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {A4_PT[0]} {A4_PT[1]}] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>".encode(),
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--size-cm", type=float, default=10.0)
    args = parser.parse_args()
    if not 1 <= args.size_cm <= 16:
        parser.error("--size-cm must be from 1 to 16 to fit on A4 with a white margin")
    args.folder.mkdir(parents=True, exist_ok=True)

    dictionary = cv2.aruco.getPredefinedDictionary(MARKER_DICTIONARY)
    modules = cv2.aruco.generateImageMarker(dictionary, MARKER_ID, MODULES) > 0
    (args.folder / "marker_a4.pdf").write_bytes(marker_pdf(modules, args.size_cm))
    image = cv2.aruco.generateImageMarker(dictionary, MARKER_ID, 900)
    cv2.imwrite(str(args.folder / "marker_screen.png"),
                cv2.copyMakeBorder(image, 200, 200, 200, 200, cv2.BORDER_CONSTANT, value=255))
    print(f"Saved marker_a4.pdf and marker_screen.png in {args.folder}")


if __name__ == "__main__":
    main()
