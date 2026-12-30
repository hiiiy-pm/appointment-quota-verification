"""Export vector figures."""

from pathlib import Path
import matplotlib as mpl
import pymupdf
import shutil, subprocess

FIGURES = Path(__file__).resolve().parents[1] / "output" / "figures"


def save_figure(fig, number, **kwargs):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / ("Figure_" + str(number))
    with mpl.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "advising"}):
        for ax in fig.axes:
            for layer in list(ax.images):
                values = layer.get_array()
                rows, columns = values.shape
                ax.pcolormesh(
                    [x - 0.5 for x in range(columns + 1)],
                    [y - 0.5 for y in range(rows + 1)],
                    values,
                    shading="flat",
                    norm=layer.norm,
                    cmap=layer.cmap,
                    zorder=layer.zorder,
                )
                layer.remove()
        fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None}, **kwargs)
        fig.savefig(path.with_suffix(".svg"), metadata={"Date": None}, **kwargs)
    if str(number) in {"1", "2", "3"}:
        with pymupdf.open(path.with_suffix(".pdf")) as pdf:
            page = pdf[0].get_pixmap(matrix=pymupdf.Matrix(4, 4))
            page.save(path.with_suffix(".png"))
        if shutil.which("pdftoppm"):
            try:
                subprocess.run(
                    [
                        "pdftoppm",
                        "-r",
                        "600",
                        "-singlefile",
                        "-tiff",
                        "-tiffcompression",
                        "lzw",
                        str(path.with_suffix(".pdf")),
                        str(path),
                    ],
                    check=True,
                )
                return
            except (OSError, subprocess.CalledProcessError):
                print("Poppler TIFF unavailable. Rendering the saved PDF with PyMuPDF.")
        from PIL import Image
        with pymupdf.open(path.with_suffix(".pdf")) as pdf:
            pix = pdf[0].get_pixmap(dpi=600, colorspace=pymupdf.csRGB)
            with Image.frombytes("RGB", (pix.width, pix.height), pix.samples) as image:
                image.save(path.with_suffix(".tif"), dpi=(600,600), compression="tiff_lzw")
