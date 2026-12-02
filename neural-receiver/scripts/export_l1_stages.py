#!/usr/bin/env python3
"""Export classical L1 receiver tensors to CSV (Sionna 2.x / PyTorch).

  ./scripts/drun run python neural-receiver/scripts/export_l1_stages.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

import sionna as sn
from sionna.phy.channel import OFDMChannel
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.mapping import BinarySource
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import LSChannelEstimator, LMMSEEqualizer, ResourceGrid, ResourceGridMapper
from sionna.phy.utils import ebnodb2no

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "neural-receiver"))

OUT = ROOT / "mag" / "presentation" / "my_stuff" / "data" / "l1"


def write_csv(path: Path, header: list[str], rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main() -> None:
    sn.phy.config.seed = 7
    NUM_BPS = 2
    K, N = 256, 512
    coderate = K / N
    batch_size = 4
    ebno_db = 8.0

    encoder = sn.phy.fec.ldpc.LDPC5GEncoder(K, N)
    constellation = sn.phy.mapping.Constellation("qam", NUM_BPS)
    mapper = sn.phy.mapping.Mapper(constellation=constellation)
    demapper = sn.phy.mapping.Demapper("app", constellation=constellation)
    decoder = sn.phy.fec.ldpc.LDPC5GDecoder(encoder, hard_out=True)
    source = BinarySource()

    rg = ResourceGrid(
        num_ofdm_symbols=14,
        fft_size=64,
        subcarrier_spacing=30e3,
        cyclic_prefix_length=6,
        pilot_pattern="kronecker",
        pilot_ofdm_symbol_indices=[2, 11],
    )
    rg_mapper = ResourceGridMapper(rg)
    tdl = TDL(model="A", delay_spread=30e-9, carrier_frequency=3.5e9)
    ofdm_ch = OFDMChannel(tdl, rg, add_awgn=True, normalize_channel=True, return_channel=True)
    stream_mgmt = StreamManagement(np.ones([1, 1], int), 1)
    ch_est = LSChannelEstimator(rg, interpolation_type="nn")
    equalizer = LMMSEEqualizer(rg, stream_mgmt)

    no = ebnodb2no(ebno_db, NUM_BPS, coderate)
    bits = source([batch_size, K])
    cw = encoder(bits)
    x_sym = mapper(cw)
    x_grid = rg_mapper(x_sym.reshape(batch_size, 1, 1, -1))

    y_grid, h_freq = ofdm_ch(x_grid, no)
    h_hat, err_var = ch_est(y_grid, no)
    x_hat, _ = equalizer(y_grid, h_hat, err_var, no)
    llr = demapper(x_hat.reshape(batch_size, -1), no)
    _ = decoder(llr)

    y_np = y_grid[0, 0, 0].detach().cpu().numpy()
    h_np = h_freq[0, 0, 0, 0, 0].detach().cpu().numpy()
    h_hat_np = h_hat[0, 0, 0, 0].detach().cpu().numpy()
    x_hat_np = x_hat[0, 0, 0].detach().cpu().numpy()

    num_ofdm, fft_size = y_np.shape
  # Illustrative time series from first row of grid (pedagogical FFT input)
    fft_rows = [[n, float(np.real(y_np[0, n % fft_size]))] for n in range(fft_size + 6)]
    write_csv(OUT / "fft_time.csv", ["n", "r"], fft_rows)

    fft_g = [
        [ksc, s, f"{abs(y_np[s, ksc]):.6f}"]
        for s in range(num_ofdm)
        for ksc in range(fft_size)
    ]
    write_csv(OUT / "fft_grid.csv", ["k", "s", "mag"], fft_g)

    ls_truth = [[ksc, float(abs(h_np[ksc]))] for ksc in range(fft_size)]
    write_csv(OUT / "ls_truth.csv", ["k", "h_mag"], ls_truth)

    pilot_sym = list(rg.pilot_ofdm_symbol_indices)
    mask = rg.pilot_pattern.mask[0, 0, 0].cpu().numpy()
    pilots = []
    for s in pilot_sym:
        for ksc in range(fft_size):
            if mask[s, ksc]:
                pilots.append([ksc, int(s), float(abs(h_hat_np[s, ksc]))])
    write_csv(OUT / "ls_pilot.csv", ["k", "s", "h_hat"], pilots)

    write_csv(
        OUT / "interp_full.csv",
        ["k", "h_hat"],
        [[ksc, float(abs(h_hat_np[0, ksc]))] for ksc in range(fft_size)],
    )
    write_csv(OUT / "interp_truth.csv", ["k", "h_mag"], ls_truth)
    pil_k = sorted({p[0] for p in pilots})
    write_csv(OUT / "interp_pilot.csv", ["k", "h_mag"], [[ksc, float(abs(h_np[ksc]))] for ksc in pil_k])

    y_flat = y_np.reshape(-1)
    x_flat = x_hat_np.reshape(-1)
    idx = np.linspace(0, len(y_flat) - 1, min(120, len(y_flat)), dtype=int)
    write_csv(
        OUT / "lmmse_in.csv",
        ["x", "y"],
        [[f"{np.real(y_flat[i]):.5f}", f"{np.imag(y_flat[i]):.5f}"] for i in idx],
    )
    write_csv(
        OUT / "lmmse_out.csv",
        ["x", "y"],
        [[f"{np.real(x_flat[i]):.5f}", f"{np.imag(x_flat[i]):.5f}"] for i in idx],
    )

    llr_np = llr[0].detach().cpu().numpy()
    hist, edges = np.histogram(llr_np, bins=40, range=(-8, 8))
    write_csv(
        OUT / "demap_llr.csv",
        ["llr", "count0", "count1"],
        [[f"{(edges[i] + edges[i + 1]) / 2:.3f}", int(hist[i]), 0] for i in range(len(hist))],
    )

    sq12 = 1.0 / np.sqrt(2)
    ideal = np.array(
        [[sq12, sq12, 0, "00"], [-sq12, sq12, 1, "01"], [-sq12, -sq12, 2, "11"], [sq12, -sq12, 3, "10"]]
    )
    write_csv(OUT / "demap_ideal.csv", ["x", "y", "cls", "bits"], ideal.tolist())

    def nearest_cls(xc: complex) -> int:
        pts = ideal[:, :2].astype(float)
        d2 = (pts[:, 0] - xc.real) ** 2 + (pts[:, 1] - xc.imag) ** 2
        return int(np.argmin(d2))

    write_csv(
        OUT / "demap_points.csv",
        ["x", "y", "cls"],
        [
            [f"{np.real(x_flat[i]):.5f}", f"{np.imag(x_flat[i]):.5f}", nearest_cls(x_flat[i])]
            for i in idx
        ],
    )

    print(f"Exported Sionna L1 CSV to {OUT}")


if __name__ == "__main__":
    main()