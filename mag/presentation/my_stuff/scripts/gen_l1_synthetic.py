#!/usr/bin/env python3
"""Generate illustrative CSV data for L1 classical receiver PGFPlots slides (stdlib only)."""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "l1"
OUT.mkdir(parents=True, exist_ok=True)

N_FFT = 64
CP = 6
N_SYM = 14
PILOT_SYM = (2, 11)
RNG = random.Random(42)

SQ12 = 1.0 / math.sqrt(2)
QPSK_IDEAL = [
    (SQ12, SQ12, 0, "00"),
    (-SQ12, SQ12, 1, "01"),
    (-SQ12, -SQ12, 2, "11"),
    (SQ12, -SQ12, 3, "10"),
]


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def synth_fft_time() -> None:
    """One OFDM symbol: time-domain real part with CP."""
    rows = []
    sym_len = N_FFT + CP
    for n in range(sym_len):
        if n < CP:
            r = 0.35 * math.cos(2 * math.pi * (n + N_FFT - CP) / N_FFT)
        else:
            k = n - CP
            r = 0.35 * math.cos(2 * math.pi * k / N_FFT + 0.4)
        rows.append([n, r])
    write_csv(OUT / "fft_time.csv", ["n", "r"], rows)


def synth_fft_grid() -> None:
    rows = []
    for s in range(N_SYM):
        for k in range(N_FFT):
            h = 0.4 + 0.35 * math.sin(2 * math.pi * k / 17 + s * 0.3)
            mag = abs(h) * (0.9 + 0.1 * RNG.random())
            rows.append([k, s, f"{mag:.6f}"])
    write_csv(OUT / "fft_grid.csv", ["k", "s", "mag"], rows)


def synth_fft_freq() -> None:
    """|Y[k]| after FFT of one OFDM symbol (illustrative, same tone model as time plot)."""
    rows = []
    for k in range(N_FFT):
        y = 0.35 * complex(math.cos(0.4 + 2 * math.pi * k / N_FFT), math.sin(0.4 + 2 * math.pi * k / N_FFT))
        rows.append([k, f"{abs(y):.6f}"])
    write_csv(OUT / "fft_freq.csv", ["k", "mag"], rows)


def channel_response() -> list[float]:
    h = []
    for k in range(N_FFT):
        h.append(
            0.55
            + 0.25 * math.cos(2 * math.pi * k / 20)
            + 0.12 * math.sin(2 * math.pi * k / 7)
        )
    return h


def synth_ls() -> None:
    h = channel_response()
    truth = [[k, abs(h[k])] for k in range(N_FFT)]
    write_csv(OUT / "ls_truth.csv", ["k", "hmag"], truth)

    pilots = []
    for s in PILOT_SYM:
        for k in range(0, N_FFT, 6):
            noise = 0.05 * (RNG.random() - 0.5)
            pilots.append([k, s, abs(h[k]) + noise])
    write_csv(OUT / "ls_pilot.csv", ["k", "s", "hhat"], pilots)


def synth_interp() -> None:
    h = channel_response()
    pilot_k = list(range(0, N_FFT, 6))

    def nn_interp(k_query: int) -> float:
        left = max((p for p in pilot_k if p <= k_query), default=pilot_k[0])
        right = min((p for p in pilot_k if p >= k_query), default=pilot_k[-1])
        if left == right:
            return abs(h[left])
        w = (k_query - left) / (right - left)
        return (1 - w) * abs(h[left]) + w * abs(h[right])

    interp = [[k, nn_interp(k)] for k in range(N_FFT)]
    truth = [[k, abs(h[k])] for k in range(N_FFT)]
    write_csv(OUT / "interp_full.csv", ["k", "hhat"], interp)
    write_csv(OUT / "interp_truth.csv", ["k", "hmag"], truth)
    pil = [[k, abs(h[k])] for k in pilot_k]
    write_csv(OUT / "interp_pilot.csv", ["k", "hmag"], pil)


def _cmul(a: complex, b: complex) -> complex:
    return complex(a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real)


def synth_lmmse_and_demap() -> None:
    """QPSK through fading channel + noise, then simplified LMMSE (scale by 1/h)."""
    theta = math.radians(35)
    h = 0.6 * complex(math.cos(theta), math.sin(theta))
    h_conj = h.conjugate()
    denom = abs(h) ** 2 + 0.08

    rows_in: list[list] = []
    rows_out: list[list] = []
    rows_demap: list[list] = []

    for _ in range(120):
        ix, iy, cls, _bits = QPSK_IDEAL[RNG.randrange(4)]
        x = complex(ix, iy)
        n = complex(RNG.gauss(0, 0.07), RNG.gauss(0, 0.07))
        y = _cmul(h, x) + n
        rows_in.append([f"{y.real:.5f}", f"{y.imag:.5f}"])

        x_hat = _cmul(h_conj / denom, y)
        rows_out.append([f"{x_hat.real:.5f}", f"{x_hat.imag:.5f}"])
        rows_demap.append([f"{x_hat.real:.5f}", f"{x_hat.imag:.5f}", cls])

    write_csv(OUT / "lmmse_in.csv", ["x", "y"], rows_in)
    write_csv(OUT / "lmmse_out.csv", ["x", "y"], rows_out)
    write_csv(OUT / "demap_points.csv", ["x", "y", "cls"], rows_demap)

    ideal = [[f"{x:.5f}", f"{y:.5f}", cls, bits] for x, y, cls, bits in QPSK_IDEAL]
    write_csv(OUT / "demap_ideal.csv", ["x", "y", "cls", "bits"], ideal)


def synth_demapper() -> None:
    """Keep LLR histogram for optional use; slides use constellation."""
    bins = 40
    rows = []
    for b in range(bins):
        center = -8 + b * (16 / bins)
        v0 = math.exp(-((center + 2.5) ** 2) / 3.0)
        v1 = math.exp(-((center - 2.5) ** 2) / 3.0)
        rows.append([f"{center:.3f}", f"{120 * v0:.4f}", f"{120 * v1:.4f}"])
    write_csv(OUT / "demap_llr.csv", ["llr", "count0", "count1"], rows)


def synth_ldpc() -> None:
    rows = []
    for snr in range(0, 11, 2):
        ber_u = 10 ** (-(snr / 5 + 0.3))
        bler = 10 ** (-(snr / 4.0))
        if snr < 2:
            bler = min(bler, 0.5)
        rows.append([snr, f"{ber_u:.6e}", f"{bler:.6e}"])
    write_csv(OUT / "ldpc_curve.csv", ["snrdb", "beruncoded", "blerldpc"], rows)


def main() -> None:
    synth_fft_time()
    synth_fft_freq()
    synth_fft_grid()
    synth_ls()
    synth_interp()
    synth_lmmse_and_demap()
    synth_demapper()
    synth_ldpc()
    print(f"Wrote CSV to {OUT}")


if __name__ == "__main__":
    main()