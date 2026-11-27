"""
EECE 640 - Wireless Communication, Class Project
SISO OFDM experiment: perfect CSI and pilot-based LS estimation.

Run from the repository root:
    python -B Receiver/pilot_ofdm_experiment.py --check-only
    python -B Receiver/pilot_ofdm_experiment.py

Uses the existing transmitter, multipath channel and ZF receiver. The channel
is constant over a frame, and every subcarrier carries training. SNR is Es/N0.
BER counts payload bits only; channel uses include training and cyclic prefixes.
Figures, CSV and JSON are saved under Receiver/results/ofdm_estimation.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
sys.dont_write_bytecode = True
DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Channel.MIMOLTapChannel import MIMOLTapChannel
from Receiver.receiver import Receiver
from Transmitter.Transmitter import Constellation, Transmitter, Waveform


# ---------- Frame simulation ----------

def run_frame(receiver, transmitter, training, data_symbols, taps, N0, seed, frame):
    """Send training and data through one channel realization, then decode both ways."""
    n = receiver.waveform.n_subcarriers
    cp = receiver.waveform.cyclic_prefix
    rng = np.random.default_rng(np.random.SeedSequence([seed, frame]))
    bits = rng.integers(0, 2, data_symbols * n * transmitter.k)
    Xp = transmitter.constellation.table[rng.integers(0, transmitter.M, (training, n))]
    s = transmitter.map_bits(bits)
    x = transmitter.waveform.modulate(np.concatenate((Xp.ravel(), s)))

    # The channel uses the global RNG; restore it after generating this frame.
    state = np.random.get_state()
    np.random.seed(np.random.SeedSequence([seed, frame, 1]).generate_state(1)[0])
    try:
        Y, h = MIMOLTapChannel(taps, x[None, :], N0, 1, 1)
    finally:
        np.random.set_state(state)
    Y = Y[0, :x.size]
    pilot_end = training * (n + cp)
    yd = Y[pilot_end:]
    Hf = np.fft.fft(h[0, 0], n)

    start = time.perf_counter()
    Hhat = receiver.estimate_siso_ofdm_channel(Y[:pilot_end], Xp)
    estimate_seconds = time.perf_counter() - start
    start = time.perf_counter()
    perfect_bits = receiver.decode_ofdm_mimo(yd, Hf, method="zf", freq_domain=True)
    perfect_seconds = time.perf_counter() - start
    start = time.perf_counter()
    estimated_bits = receiver.decode_ofdm_mimo(yd, Hhat, method="zf", freq_domain=True)
    estimated_seconds = time.perf_counter() - start

    metrics = {
        "bits": int(bits.size), "symbols": int(s.size), "channel_uses": int(x.size),
        "bit_errors_perfect": int(np.count_nonzero(perfect_bits != bits)),
        "bit_errors_estimated": int(np.count_nonzero(estimated_bits != bits)),
        "symbol_errors_perfect": int(np.count_nonzero(
            receiver.bits_to_indices(perfect_bits) != receiver.bits_to_indices(bits))),
        "symbol_errors_estimated": int(np.count_nonzero(
            receiver.bits_to_indices(estimated_bits) != receiver.bits_to_indices(bits))),
        "squared_error": float(np.sum(np.abs(Hhat - Hf) ** 2)),
        "channel_power": float(np.sum(np.abs(Hf) ** 2)),
        "transmitted_energy": float(np.vdot(x, x).real),
        "estimate_seconds": estimate_seconds, "perfect_decode_seconds": perfect_seconds,
        "estimated_decode_seconds": estimated_seconds,
    }
    return metrics, Hf, Hhat


# ---------- Numerical checks ----------

def sanity_checks():
    """Check noiseless recovery, pilot inputs and the LS error variance."""
    const = Constellation("QAM", 4)
    rx = Receiver(const, Waveform("OFDM", 16, 4))
    tx = Transmitter(const, rx.waveform)
    checks = []
    for training in (1, 2, 4):
        metrics, Hf, Hhat = run_frame(rx, tx, training, 2, 3, 0, 440, 0)
        if not np.allclose(Hhat, Hf, atol=1e-12, rtol=1e-12):
            raise AssertionError("Noiseless channel estimation failed.")
        if metrics["bit_errors_perfect"] or metrics["bit_errors_estimated"]:
            raise AssertionError("Noiseless payload recovery failed.")
    checks.append("Noiseless channel and payload recovery: 1, 2 and 4 training symbols")

    Xp = np.ones((1, 16), dtype=complex)
    yp = np.zeros(20, dtype=complex)
    if np.any(rx.estimate_siso_ofdm_channel(yp, Xp) != 0):
        raise AssertionError("A zero channel must produce a zero estimate.")
    for bad_received, bad_pilots in (
        (yp[:-1], Xp), (yp, np.zeros_like(Xp)),
        (yp, Xp[:, :-1]), (yp * np.nan, Xp),
    ):
        try:
            rx.estimate_siso_ofdm_channel(bad_received, bad_pilots)
        except ValueError:
            continue
        raise AssertionError("Invalid pilot input was accepted.")
    checks.append("Zero channel accepted; incomplete, zero-energy and nonfinite pilots rejected")

    rng = np.random.default_rng(441)
    Hf = np.fft.fft([1, 0.2j, -0.1], 16)
    for training in (1, 4):
        Xp = np.ones((training, 16), dtype=complex)
        errors = []
        for _ in range(100):
            noise = np.sqrt(0.2 / 2) * (rng.normal(size=Xp.shape)
                                      + 1j * rng.normal(size=Xp.shape))
            yp = rx.waveform.modulate((Xp * Hf + noise).ravel())
            Hhat = rx.estimate_siso_ofdm_channel(yp, Xp)
            errors.extend(np.abs(Hhat - Hf) ** 2)
        expected = 0.2 / training
        if abs(np.mean(errors) - expected) > 6 * expected / np.sqrt(len(errors)):
            raise AssertionError("LS mean squared error disagrees with theory.")
    checks.append("LS MSE agrees with N0 / total pilot energy within six standard errors")
    return checks


# ---------- Results ----------

def summarize(totals, frames, training, snr_db, N0, n, data_symbols):
    """Error rates, estimation error and per-frame timings from accumulated counts."""
    row = {"training_symbols": training, "snr_db": snr_db, "N0": N0,
           "frames": frames, "bits": totals["bits"], "symbols": totals["symbols"],
           "channel_uses": totals["channel_uses"],
           "training_fraction": training / (training + data_symbols),
           "mse": totals["squared_error"] / (frames * n), "mse_theory": N0 / training,
           "nmse": totals["squared_error"] / totals["channel_power"],
           "payload_rate": totals["bits"] / totals["channel_uses"],
           "mean_frame_energy": totals["transmitted_energy"] / frames,
           "estimate_ms_per_frame": 1000 * totals["estimate_seconds"] / frames}
    for version in ("perfect", "estimated"):
        errors = totals["bit_errors_" + version]
        row["bit_errors_" + version] = errors
        row["symbol_errors_" + version] = totals["symbol_errors_" + version]
        row["ber_" + version] = errors / totals["bits"]
        row["ser_" + version] = totals["symbol_errors_" + version] / totals["symbols"]
        row["correct_bits_per_use_" + version] = (totals["bits"] - errors) / totals["channel_uses"]
        row[version + "_decode_ms_per_frame"] = 1000 * totals[version + "_decode_seconds"] / frames
    return row


def save_results(output, report):
    (output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = report["results"]
    if rows:
        with (output / "results.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


# ---------- Figures ----------

def save_figures(output, report):
    rows = report["results"]
    training_values = report["settings"]["pilots"]

    def finish(fig, ax, title, xlabel, ylabel, filename):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)

    selected = [r for r in rows if r["training_symbols"] == min(training_values)]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for version, label in (("perfect", "Perfect CSI"), ("estimated", "Estimated CSI")):
        values = [r["ber_" + version] or np.nan for r in selected]
        ax.semilogy([r["snr_db"] for r in selected], values, "o-", label=label)
    finish(fig, ax, "BER vs SNR", "Es/N0 (dB)", "BER", "ber_vs_snr.png")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, training in enumerate(training_values):
        selected = [r for r in rows if r["training_symbols"] == training]
        snr = [r["snr_db"] for r in selected]
        label = f"{training} training symbol" + ("s" if training != 1 else "")
        ax.semilogy(snr, [r["mse"] for r in selected], "o-", label=label)
        ax.semilogy(snr, [r["mse_theory"] for r in selected], "--", color="0.4",
                    label="LS theory" if i == 0 else None)
    finish(fig, ax, "Channel estimation error", "Es/N0 (dB)", "Mean squared error", "channel_mse.png")

    example = report["example"]
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True)
    for ax, part in zip(axes, ("real", "imag")):
        ax.plot(example["true_" + part], label="True channel")
        ax.plot(example["estimated_" + part], ".-", markersize=3, label="Estimated channel")
        ax.set_ylabel("Real(H)" if part == "real" else "Imag(H)")
        ax.grid(True, alpha=0.3)
    axes[0].set_title(f"Channel response ({example['snr_db']:g} dB)")
    axes[0].legend()
    axes[1].set_xlabel("Subcarrier index")
    fig.tight_layout()
    fig.savefig(output / "channel_example.png", dpi=160)
    plt.close(fig)

    snr_values = sorted({r["snr_db"] for r in rows})
    shown = sorted({snr_values[0], snr_values[len(snr_values) // 2], snr_values[-1]})
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for snr in shown:
        selected = [r for r in rows if r["snr_db"] == snr]
        ax.plot([r["training_symbols"] for r in selected],
                [r["correct_bits_per_use_estimated"] for r in selected], "o-", label=f"{snr:g} dB")
    selected = [r for r in rows if r["snr_db"] == snr_values[0]]
    ax.plot([r["training_symbols"] for r in selected], [r["payload_rate"] for r in selected],
            "--", color="0.4", label="Payload rate")
    ax.set_xticks(training_values)
    finish(fig, ax, "Training overhead", "Training symbols per frame", "Correct bits / channel use",
           "training_tradeoff.png")


# ---------- Experiment ----------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=500)
    parser.add_argument("--snr-db", type=float, nargs="+", default=[0, 5, 10, 15, 20])
    parser.add_argument("--pilots", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seed", type=int, default=440)
    parser.add_argument("--subcarriers", type=int, default=64)
    parser.add_argument("--cp", type=int, default=8)
    parser.add_argument("--taps", type=int, default=4)
    parser.add_argument("--data-symbols", type=int, default=8)
    parser.add_argument("--output", default="results/ofdm_estimation")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if min(args.frames, args.subcarriers, args.taps, args.data_symbols, *args.pilots) < 1 or args.seed < 0:
        parser.error("Frame counts, block sizes, taps and training counts must be positive; seed must be nonnegative.")
    if not 0 <= args.cp < args.subcarriers or args.cp < args.taps - 1:
        parser.error("CP must be at least taps - 1 and less than the subcarrier count.")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        noise_variances = np.power(10.0, -np.asarray(args.snr_db) / 10)
    if not np.isfinite(noise_variances).all() or np.any(noise_variances <= 0):
        parser.error("SNR values must give finite, positive noise variances.")
    args.pilots = sorted(set(args.pilots))
    args.snr_db = sorted(set(args.snr_db))
    checks = sanity_checks()
    for check in checks:
        print("PASS:", check, flush=True)
    if args.check_only:
        return 0

    output = (DIRECTORY / args.output).resolve()
    if not output.is_relative_to(DIRECTORY / "results"):
        parser.error("Output must stay inside Receiver/results.")
    output.mkdir(parents=True, exist_ok=True)
    const = Constellation("QAM", 4, A=1)
    wf = Waveform("OFDM", args.subcarriers, args.cp)
    rx = Receiver(const, wf)
    tx = Transmitter(const, wf)
    sources = [Path(__file__), DIRECTORY / "receiver.py",
               DIRECTORY.parent / "Transmitter/Transmitter.py", DIRECTORY.parent / "Channel/MIMOLTapChannel.py"]
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "settings": vars(args) | {"modulation": "QPSK", "symbol_energy": 1, "detector": "ZF",
                                   "channel": "block-static Rayleigh multipath", "snr_definition": "Es/N0"},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "matplotlib": matplotlib.__version__},
        "source_sha256": {str(p.relative_to(DIRECTORY.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sources},
        "notes": ["Both decoders use identical received payload samples and include training/CP overhead.",
                  "Frame seeds reuse payload bits and channels across SNR and training settings.",
                  "True taps are used only for the perfect-CSI decoder and scoring, never for estimation.",
                  "Timing excludes frame preparation; all timing fields are per-frame means.",
                  "Correct bits/use is a bit-level metric, not packet/CRC throughput.",
                  "Zero observed BER points are omitted from the logarithmic BER figure."],
        "checks": checks, "results": [], "example": None,
    }
    start = time.perf_counter()
    example_snr = min(args.snr_db, key=lambda s: abs(s - 10))
    for training in args.pilots:
        for snr in args.snr_db:
            N0 = 10 ** (-snr / 10)
            totals = {}
            for frame in range(args.frames):
                metrics, Hf, Hhat = run_frame(
                    rx, tx, training, args.data_symbols, args.taps, N0, args.seed, frame
                )
                for name, value in metrics.items():
                    totals[name] = totals.get(name, 0) + value
                if training == args.pilots[0] and snr == example_snr and frame == 0:
                    report["example"] = {"snr_db": snr, "training_symbols": training,
                                         "true_real": Hf.real.tolist(), "true_imag": Hf.imag.tolist(),
                                         "estimated_real": Hhat.real.tolist(), "estimated_imag": Hhat.imag.tolist()}
            row = summarize(totals, args.frames, training, snr, N0, args.subcarriers, args.data_symbols)
            report["results"].append(row)
            report["elapsed_seconds"] = time.perf_counter() - start
            save_results(output, report)
            print(f"Training={training}, SNR={snr:g} dB: BER perfect={row['ber_perfect']:.5f}, "
                  f"estimated={row['ber_estimated']:.5f}, MSE={row['mse']:.5f} "
                  f"(theory {row['mse_theory']:.5f})", flush=True)
    save_figures(output, report)
    report["elapsed_seconds"] = time.perf_counter() - start
    save_results(output, report)
    print(f"Saved four figures, results.csv and results.json to {output}")
    print(f"Experiment time: {report['elapsed_seconds']:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
