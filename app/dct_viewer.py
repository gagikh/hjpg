"""DCT viewer: the DCT step by step (1D), on 8x8 image blocks, and the JPEG pipeline that nvJPEG decodes.

    pip install PyQt5 matplotlib pillow numpy
    python dct_viewer.py [image]
Optional, for the real nvJPEG button: pip install nvidia-nvimgcodec-cu12  (or torch + torchvision with CUDA)
"""
import sys

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt5 import QtCore, QtWidgets

import dct_core as D
import jpeg_model as J
import nvjpeg_backend as NV

STEPS_1D = [
    ("1. Signal", "N real samples x[m]. Each sits at the centre of a cell, at position m + 1/2."),
    ("2. Mirror to 2N", "Append the signal reversed. The mirror lines fall between samples (dashed), at -1/2 and "
                        "N - 1/2, so the doubled signal has no jump where the copies meet."),
    ("3. DFT of the mirror", "The 2N-point DFT of the even signal. Its imaginary part is not zero yet: the "
                             "symmetry centre is at -1/2, not 0."),
    ("4. Half-sample shift", "Multiply by W_4N^k = exp(-i pi k / 2N): the imaginary part vanishes. The first N "
                             "real values, scaled, are the DCT. The matrix form X = C x is on the right."),
    ("5. Sum of cosines", "x is rebuilt as a sum of basis cosines weighted by X[k]. Shown: the first few terms "
                          "and their running sum."),
    ("6. Keep K numbers", "Keep only the K lowest DCT coefficients, against the K lowest real numbers of the "
                          "plain DFT. The DFT rings at the edges; the DCT does not."),
]

STAGES = [
    ("Encode 1: RGB input", "The picture as the camera stores it."),
    ("Encode 2: YCbCr", "Brightness Y and two colour-difference planes Cb, Cr. The eye is far less sharp for colour."),
    ("Encode 3: chroma 4:2:0", "Cb and Cr averaged over 2x2 pixels: half the data gone before any DCT."),
    ("Encode 4: 8x8 DCT", "Each 8x8 block (minus 128) becomes 64 coefficients. log |coefficient| per block: "
                          "energy sits in the top-left (low frequency) corner of every block."),
    ("Encode 5: quantize", "Divide by the quality-scaled table and round. Most high-frequency coefficients "
                           "become 0 (dark). This is the only lossy step besides subsampling."),
    ("Bitstream: zigzag + Huffman", "Coefficients in zigzag order, runs of zeros and sizes Huffman-coded. "
                                    "Decoding this is serial: nvJPEG does it on the CPU or in the hardware "
                                    "JPEG engine (A100, H100)."),
    ("Decode 1: dequantize", "nvJPEG multiplies each coefficient back by its table entry."),
    ("Decode 2: IDCT", "8x8 inverse DCT per block (C^T B C): the GPU-parallel part of nvJPEG's decode."),
    ("Decode 3: upsample + colour", "Chroma back to full size, YCbCr to RGB: the decoded picture."),
    ("Error |decoded - original|", "Amplified 8x. Errors gather at edges and in fine texture: the blocks' "
                                   "high frequencies were quantized away."),
]


class Canvas(FigureCanvasQTAgg):
    def __init__(self, w=8, h=5):
        self.fig = Figure(figsize=(w, h), layout="constrained")
        super().__init__(self.fig)


def explainer():
    lab = QtWidgets.QLabel()
    lab.setWordWrap(True)
    lab.setMinimumHeight(48)
    lab.setStyleSheet("padding: 6px;")
    return lab


class Tab1D(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.sig = QtWidgets.QComboBox()
        self.sig.addItems(D.SIGNALS)
        self.n = QtWidgets.QSpinBox()
        self.n.setRange(8, 128)
        self.n.setValue(32)
        self.step = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.step.setRange(0, len(STEPS_1D) - 1)
        self.step_name = QtWidgets.QLabel()
        self.step_name.setMinimumWidth(170)
        self.keep = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.keep.setRange(2, 32)
        self.keep.setValue(6)
        self.keep_lab = QtWidgets.QLabel()
        bar = QtWidgets.QHBoxLayout()
        for w in (QtWidgets.QLabel("Signal"), self.sig, QtWidgets.QLabel("N"), self.n,
                  QtWidgets.QLabel("Step"), self.step, self.step_name,
                  QtWidgets.QLabel("Keep K"), self.keep, self.keep_lab):
            bar.addWidget(w)
        self.canvas = Canvas()
        self.text = explainer()
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.text)
        for w in (self.sig, self.n):
            w.currentIndexChanged.connect(self.draw) if isinstance(w, QtWidgets.QComboBox) else w.valueChanged.connect(self.draw)
        self.step.valueChanged.connect(self.draw)
        self.keep.valueChanged.connect(self.draw)
        self.draw()

    def draw(self):
        n = self.n.value()
        self.keep.setMaximum(n)
        K = min(self.keep.value(), n)
        s = self.step.value()
        self.step_name.setText(STEPS_1D[s][0])
        self.keep_lab.setText(str(K))
        self.text.setText(STEPS_1D[s][1])
        x = D.test_signal(self.sig.currentText(), n)
        Y, sh, X = D.dct_via_fft(x)
        fig = self.canvas.fig
        fig.clear()
        m = np.arange(n)
        if s == 0:
            ax = fig.add_subplot(111)
            ax.stem(m, x)
            ax.set_xlabel("m")
            ax.set_title("x[m]")
        elif s == 1:
            ax = fig.add_subplot(111)
            mm = np.arange(2 * n)
            ax.stem(mm[:n], x, linefmt="C0-", markerfmt="C0o", basefmt=" ")
            ax.stem(mm[n:], x[::-1], linefmt="C1-", markerfmt="C1o", basefmt=" ")
            for p in (-0.5, n - 0.5, 2 * n - 0.5):
                ax.axvline(p, ls="--", c="gray")
            ax.set_title("mirror(x): original (blue) + reversed copy (orange)")
            ax.set_xlabel("m")
        elif s in (2, 3):
            ax1 = fig.add_subplot(121 if s == 3 else 111)
            k = np.arange(2 * n)
            z = Y if s == 2 else sh
            ax1.plot(k, z.real, "o-", ms=3, label="real")
            ax1.plot(k, z.imag, "o-", ms=3, label="imag")
            ax1.axvspan(-0.5, n - 0.5, color="C2", alpha=0.08)
            ax1.legend()
            ax1.set_xlabel("k")
            ax1.set_title("DFT_2N(mirror)" if s == 2 else "W_4N^k DFT_2N(mirror): real; first N = DCT")
            if s == 3:
                ax2 = fig.add_subplot(122)
                im = ax2.imshow(D.dct_matrix(n), cmap="RdBu_r", vmin=-0.4, vmax=0.4)
                ax2.set_title(f"C ({n}x{n}): row k = k-th cosine")
                ax2.set_xlabel("m")
                ax2.set_ylabel("k")
                fig.colorbar(im, ax=ax2, shrink=0.8)
        elif s == 4:
            ax = fig.add_subplot(111)
            C = D.dct_matrix(n)
            run = np.zeros(n)
            for k in range(min(6, n)):
                term = X[k] * C[k]
                run = run + term
                ax.plot(m, term, lw=1, alpha=0.6, label=f"X[{k}] c_{k}")
            ax.plot(m, run, "k-", lw=2, label="sum of first 6")
            ax.plot(m, x, "o", c="gray", ms=3, label="x")
            ax.legend(fontsize=8, ncol=2)
        else:
            ax = fig.add_subplot(121)
            rd = D.idct(np.where(np.arange(n) < K, X, 0))
            rf = D.dft_truncate(x, K)
            ax.plot(m, x, "o", c="gray", ms=3, label="x")
            ax.plot(m, rd, "-", c="C2", lw=2, label=f"DCT, K={K}: err {100 * D.rel_err(rd, x):.2f} %")
            ax.plot(m, rf, "-", c="C3", lw=1.5, label=f"DFT, K={K}: err {100 * D.rel_err(rf, x):.2f} %")
            ax.legend(fontsize=8)
            ax2 = fig.add_subplot(122)
            ax2.semilogy(np.abs(X) + 1e-16, "o-", ms=3, c="C2", label="|DCT|")
            F = np.abs(np.fft.rfft(x)) / np.sqrt(n)
            ax2.semilogy(np.arange(len(F)) * 2, F + 1e-16, "o-", ms=3, c="C3", label="|DFT| (at 2f: 2 reals each)")
            ax2.axvline(K - 0.5, ls="--", c="gray")
            ax2.set_title("coefficient size: energy compaction")
            ax2.legend(fontsize=8)
        self.canvas.draw_idle()


class ImageState(QtCore.QObject):
    changed = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.rgb = J.synthetic_image()
        self.name = "synthetic"

    def load(self, path):
        from PIL import Image
        img = Image.open(path).convert("RGB")
        if max(img.size) > 2048:          # the numpy model is for viewing, not speed
            img.thumbnail((2048, 2048))
        self.rgb = np.asarray(img)
        self.name = path
        self.changed.emit()


class TabBlocks(QtWidgets.QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self.by, self.bx = 21, 32          # on the disk's edge in the synthetic picture
        self.q = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.q.setRange(1, 100)
        self.q.setValue(50)
        self.q_lab = QtWidgets.QLabel()
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Click a block on the image.  Quality"))
        bar.addWidget(self.q)
        bar.addWidget(self.q_lab)
        self.canvas = Canvas(10, 6)
        self.text = explainer()
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.text)
        self.q.valueChanged.connect(self.draw)
        state.changed.connect(self.draw)
        self.canvas.mpl_connect("button_press_event", self.click)
        C = J.C8
        basis = np.ones((8 * 9 - 1, 8 * 9 - 1)) * np.nan
        for k in range(8):
            for l in range(8):
                basis[k * 9:k * 9 + 8, l * 9:l * 9 + 8] = np.outer(C[k], C[l])
        self.basis = basis
        self.draw()

    def click(self, ev):
        if ev.inaxes is self.ax_img and ev.xdata is not None:
            self.by, self.bx = int(ev.ydata) // 8, int(ev.xdata) // 8
            self.draw()

    def draw(self):
        y = J.rgb_to_ycbcr(self.state.rgb)[..., 0]
        h, w = y.shape
        self.by = min(self.by, h // 8 - 1)
        self.bx = min(self.bx, w // 8 - 1)
        qv = self.q.value()
        self.q_lab.setText(str(qv))
        blk = y[self.by * 8:self.by * 8 + 8, self.bx * 8:self.bx * 8 + 8] - 128
        B = D.dct2(blk)
        T = J.quant_table(J.LUMA_Q, qv)
        Qz = np.round(B / T)
        R = D.idct2(Qz * T)
        fig = self.canvas.fig
        fig.clear()
        gs = fig.add_gridspec(2, 4)
        self.ax_img = fig.add_subplot(gs[:, 0])
        self.ax_img.imshow(self.state.rgb)
        self.ax_img.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
            (self.bx * 8 - 0.5, self.by * 8 - 0.5), 8, 8, fill=False, ec="red", lw=2))
        self.ax_img.set_title("image (Y used)")
        self.ax_img.axis("off")
        panels = [
            (gs[0, 1], blk + 128, "8x8 block (Y)", "gray", (0, 255)),
            (gs[0, 2], np.log10(np.abs(B) + 1), "DCT  log10(|B| + 1)  (C X C^T)", "magma", None),
            (gs[0, 3], self.basis, "the 64 basis images c_k c_l^T", "RdBu_r", (-0.25, 0.25)),
            (gs[1, 1], T, f"quant table, q={qv}", "viridis", None),
            (gs[1, 2], Qz, f"quantized: {int(np.count_nonzero(Qz))} of 64 nonzero", "RdBu_r", None),
            (gs[1, 3], np.clip(R + 128, 0, 255), "decoded block (C^T B C)", "gray", (0, 255)),
        ]
        for spec, arr, title, cmap, lim in panels:
            ax = fig.add_subplot(spec)
            if lim is None and cmap == "RdBu_r":
                v = max(1, np.abs(arr).max())
                lim = (-v, v)
            ax.imshow(arr, cmap=cmap, vmin=None if lim is None else lim[0], vmax=None if lim is None else lim[1])
            ax.set_title(title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if arr.shape == (8, 8) and "quantized" in title:
                for (i, j), v in np.ndenumerate(arr):
                    if v:
                        ax.text(j, i, int(v), ha="center", va="center", fontsize=7)
        zz = Qz.ravel()[J.ZIGZAG].astype(int)
        last = int(np.nonzero(zz)[0][-1]) + 1 if np.any(zz) else 0
        self.text.setText(f"Block ({self.by}, {self.bx}). Zigzag order of the quantized block: "
                          f"{' '.join(map(str, zz[:last]))} EOB.   Error of this block: "
                          f"{np.abs(R - blk).max():.1f} grey levels at most.")
        self.canvas.draw_idle()


def block_mosaic(c):
    """(by, bx, 8, 8) -> image with each block in place."""
    return J.from_blocks(c)


class TabJpeg(QtWidgets.QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self.stages = QtWidgets.QListWidget()
        self.stages.addItems([s[0] for s in STAGES])
        self.stages.setCurrentRow(0)
        self.stages.setMaximumWidth(230)
        self.q = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.q.setRange(1, 100)
        self.q.setValue(75)
        self.q_lab = QtWidgets.QLabel()
        self.sub = QtWidgets.QCheckBox("4:2:0")
        self.sub.setChecked(True)
        load = QtWidgets.QPushButton("Load image...")
        self.backend = QtWidgets.QComboBox()
        self.backend.addItems(NV.BACKENDS)
        self.nv_btn = QtWidgets.QPushButton("Decode with nvJPEG (GPU)")
        bar = QtWidgets.QHBoxLayout()
        for w in (load, QtWidgets.QLabel("Quality"), self.q, self.q_lab, self.sub,
                  QtWidgets.QLabel("nvJPEG route"), self.backend, self.nv_btn):
            bar.addWidget(w)
        self.canvas = Canvas(10, 6)
        self.text = explainer()
        self.stats = QtWidgets.QLabel()
        self.stats.setWordWrap(True)
        self.nv_text = QtWidgets.QLabel("nvJPEG: not run yet.")
        self.nv_text.setWordWrap(True)
        self.nv_text.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        right = QtWidgets.QVBoxLayout()
        right.addWidget(self.canvas, 1)
        right.addWidget(self.text)
        right.addWidget(self.stats)
        right.addWidget(self.nv_text)
        body = QtWidgets.QHBoxLayout()
        body.addWidget(self.stages)
        body.addLayout(right, 1)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addLayout(body, 1)
        self.nv_result = None
        load.clicked.connect(self.pick)
        self.q.valueChanged.connect(self.recompute)
        self.sub.toggled.connect(self.recompute)
        self.stages.currentRowChanged.connect(self.draw)
        self.nv_btn.clicked.connect(self.run_nvjpeg)
        state.changed.connect(self.recompute)
        self.recompute()

    def pick(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif)")
        if path:
            self.state.load(path)

    def recompute(self):
        self.q_lab.setText(str(self.q.value()))
        self.enc = J.encode(self.state.rgb, self.q.value(), self.sub.isChecked())
        self.dec = J.decode(self.enc)
        self.nv_result = None
        e = self.enc
        h, w = e["h"], e["w"]
        raw = h * w * 3 * 8
        self.stats.setText(
            f"{self.state.name}: {w}x{h}.  Coefficients nonzero after quantizing: {e['nonzero']} of "
            f"{e['total_coefs']} ({100 * e['nonzero'] / e['total_coefs']:.1f} %).  Estimated bitstream "
            f"{e['bits'] / 8 / 1024:.1f} KB = {e['bits'] / (h * w):.2f} bit/pixel (raw 24), ratio "
            f"{raw / e['bits']:.0f}:1.  PSNR {J.psnr(self.dec['rgb'], e['rgb']):.2f} dB.")
        self.draw()

    def draw(self):
        s = self.stages.currentRow()
        if s < 0:
            return
        self.text.setText(STAGES[s][1])
        e, d = self.enc, self.dec
        fig = self.canvas.fig
        fig.clear()

        rows = fig.add_gridspec(2, 1, height_ratios=[3, 1]) if s == 5 else fig.add_gridspec(1, 1)

        def show3(arrs, titles, cmap="gray", vlim=(0, 255)):
            sub = rows[0].subgridspec(1, len(arrs))
            for i, (a, t) in enumerate(zip(arrs, titles)):
                ax = fig.add_subplot(sub[0, i])
                ax.imshow(a, cmap=cmap, vmin=vlim[0] if vlim else None, vmax=vlim[1] if vlim else None,
                          interpolation="nearest")
                ax.set_title(t, fontsize=9)
                ax.axis("off")

        if s == 0:
            show3([e["rgb"].astype(np.uint8)], ["RGB"], None, None)
        elif s == 1:
            show3([e["ycbcr"][..., i] for i in range(3)], ["Y", "Cb", "Cr"])
        elif s == 2:
            show3(e["planes"], [f"Y {e['planes'][0].shape[1]}x{e['planes'][0].shape[0]}",
                                f"Cb {e['planes'][1].shape[1]}x{e['planes'][1].shape[0]}",
                                f"Cr {e['planes'][2].shape[1]}x{e['planes'][2].shape[0]}"])
        elif s == 3:
            show3([np.log10(np.abs(block_mosaic(c)) + 1) for c in e["coefs"]],
                  ["Y: log10|DCT|", "Cb", "Cr"], "magma", None)
        elif s in (4, 5):
            show3([block_mosaic(q) != 0 for q in e["quant"]], ["Y: nonzero (white)", "Cb", "Cr"], "gray", (0, 1))
            if s == 5:
                zz = e["quant"][0].reshape(-1, 64)[:, J.ZIGZAG]
                frac = (zz != 0).mean(0)
                ax = fig.add_subplot(rows[1])
                ax.bar(np.arange(64), frac)
                ax.set_title("Y: share of blocks with a nonzero coefficient, by zigzag position", fontsize=9)
                ax.set_xlim(-0.5, 63.5)
        elif s == 6:
            show3([np.log10(np.abs(block_mosaic(c)) + 1) for c in d["dequant"]],
                  ["Y: log10|dequantized|", "Cb", "Cr"], "magma", None)
        elif s == 7:
            show3([np.clip(block_mosaic(r) + 128, 0, 255) for r in d["idct"]], ["Y after IDCT", "Cb", "Cr"])
        elif s == 8:
            arrs = [d["rgb"].astype(np.uint8)]
            titles = [f"decoded (numpy model), {J.psnr(d['rgb'], e['rgb']):.2f} dB"]
            if self.nv_result is not None:
                arrs.append(self.nv_result)
                titles.append("decoded by nvJPEG (GPU)")
            show3(arrs, titles, None, None)
        else:
            err = np.abs(d["rgb"] - e["rgb"]).mean(-1)
            show3([np.clip(err * 8, 0, 255)], ["|decoded - original| x 8"])
        self.canvas.draw_idle()

    def run_nvjpeg(self):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            data = NV.jpeg_bytes(self.state.rgb, self.q.value(), self.sub.isChecked())
            ref = NV.pillow_decode(data)
            img, dt, route = NV.decode(data, self.backend.currentText())
            self.nv_result = img
            h, w = img.shape[:2]
            diff = np.abs(img.astype(int) - ref.astype(int))
            self.nv_text.setText(
                f"nvJPEG via {route}: {w}x{h}, file {len(data) / 1024:.1f} KB, {dt * 1e3:.2f} ms per decode "
                f"(incl. copy to host; {w * h / dt / 1e6:.0f} Mpixel/s). Against Pillow's decode of the same "
                f"file: max |diff| {diff.max()}, mean {diff.mean():.3f} (IDCT and upsampling differ in rounding). "
                f"PSNR vs original {J.psnr(img, self.state.rgb):.2f} dB.")
            self.stages.setCurrentRow(8)
            self.draw()
        except Exception as ex:
            self.nv_text.setText(f"nvJPEG not available here:\n{ex}\nInstall nvidia-nvimgcodec-cu12 "
                                 f"(or torch + torchvision with CUDA) on a machine with an NVIDIA GPU.")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()


class Main(QtWidgets.QMainWindow):
    def __init__(self, path=None):
        super().__init__()
        self.setWindowTitle("DCT viewer: from cosines to nvJPEG")
        self.state = ImageState()
        tabs = QtWidgets.QTabWidget()
        tabs.addTab(Tab1D(), "1. DCT step by step")
        tabs.addTab(TabBlocks(self.state), "2. 8x8 blocks")
        tabs.addTab(TabJpeg(self.state), "3. JPEG pipeline / nvJPEG")
        self.setCentralWidget(tabs)
        self.resize(1400, 850)
        if path:
            self.state.load(path)


def main():
    app = QtWidgets.QApplication(sys.argv)
    w = Main(sys.argv[1] if len(sys.argv) > 1 else None)
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
