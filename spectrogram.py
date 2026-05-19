#!/usr/bin/env python3
"""
Real-time spectrogram of raw mouse movement signals.

Reads 3-byte PS/2 packets directly from /dev/input/mouseX (same as mouse_logger),
accumulates a rolling window, and renders a live STFT spectrogram via matplotlib.

Run with:  sudo python3 spectrogram.py
"""

import queue
import struct
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import sounddevice as sd
from scipy.signal import spectrogram as stft

# ── configuration ────────────────────────────────────────────────────────────

WINDOW_SECS = 4          # rolling buffer duration shown on screen
NPERSEG     = 512        # STFT window length (samples)
NOVERLAP    = 448        # 87.5 % overlap — smooth time axis
UPDATE_MS   = 80         # animation frame interval in milliseconds
SINC_L      = 10         # half-width of truncated sinc kernel (2L+1 neighbors)
AUDIO_BLOCK = 256        # audio output block size in frames

MOUSE_CONFIGS = {
    0: ("Razer Viper 8KHz", 8000, '"Razer Razer Viper 8KHz"'),
    1: ("Logitech G502 1KHz", 1000, '"Logitech G502 HERO Gaming Mouse"'),
}

# ── device detection (mirrors logger.cc grep pipeline) ──────────────────────

def find_device(grep_name: str) -> str:
    cmd = (
        "cat /proc/bus/input/devices"
        f" | grep -A5 -ne {grep_name}"
        "  | sed '/Handlers=.*mouse[0-9]/!d'"
        r" | sed -E 's/.*(mouse[0-9]+).*/\1/'"
    )
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    return f"/dev/input/{out}" if out else ""

# ── background reader thread ─────────────────────────────────────────────────

PACKET_FMT  = "3b"          # signed char: status, dx, dy
PACKET_SIZE = struct.calcsize(PACKET_FMT)

RATE_INTERVAL = 1.0   # seconds between sampling-rate reports
AUDIO_GAIN    = 20.0  # amplify tiny mouse jitter to audible level

def _reader(path: str,
            buf_t: deque, buf_x: deque, buf_y: deque,
            lock: threading.Lock,
            stop: threading.Event) -> None:
    try:
        with open(path, "rb") as f:
            count      = 0
            window_end = time.monotonic() + RATE_INTERVAL
            measured_hz = 0.0
            while not stop.is_set():
                raw = f.read(PACKET_SIZE)
                if len(raw) < PACKET_SIZE:
                    continue
                _, dx, dy = struct.unpack(PACKET_FMT, raw)
                count += 1

                now = time.monotonic()
                if now >= window_end:
                    elapsed     = now - (window_end - RATE_INTERVAL)
                    measured_hz = count / elapsed
                    count       = 0
                    window_end  = now + RATE_INTERVAL

                print(f"\rx={dx:+4d}  y={dy:+4d}   fs={measured_hz:6.0f} Hz", end="", flush=True)
                with lock:
                    buf_t.append(now)
                    buf_x.append(float(dx))
                    buf_y.append(float(dy))
    except PermissionError:
        print(f"\nPermission denied on {path} — run with sudo.", file=sys.stderr)
        stop.set()
    except Exception as exc:
        print(f"\nReader error: {exc}", file=sys.stderr)
        stop.set()


def _audio_resampler(
    buf_t: deque, buf_x: deque, buf_y: deque,
    lock: threading.Lock,
    out_q: queue.Queue,
    stop: threading.Event,
    audio_rate: int,
    fs_mouse: int,
) -> None:
    """Continuously produce sinc-interpolated audio blocks at audio_rate.

    Evaluates the Whittaker-Shannon reconstruction at exact audio output times
    rather than repeating the nearest mouse sample. Uses only the SINC_L nearest
    non-uniform neighbors on each side of each query point, so per-block cost is
    O(AUDIO_BLOCK * 2*SINC_L) regardless of buffer size.
    """
    chunk_dur = AUDIO_BLOCK / audio_rate
    # Query times lag real-time by this much so the sinc kernel always has
    # SINC_L mouse samples on both sides — avoids edge-silence artifacts.
    latency = (SINC_L + 4) / fs_mouse
    t_out = time.monotonic() - latency

    while not stop.is_set():
        t_block = np.linspace(t_out, t_out + chunk_dur, AUDIO_BLOCK, endpoint=False)

        with lock:
            t_nu = np.array(buf_t, dtype=np.float64)
            x_nu = np.array(buf_x, dtype=np.float64)
            y_nu = np.array(buf_y, dtype=np.float64)

        if len(t_nu) >= 2:
            # narrow to the window actually needed — keeps the sinc matrix tiny
            i_lo = max(0, int(np.searchsorted(t_nu, t_block[0])) - SINC_L - 1)
            i_hi = min(len(t_nu), int(np.searchsorted(t_nu, t_block[-1])) + SINC_L + 2)
            t_w = t_nu[i_lo:i_hi]
            x_chunk = sinc_resample(t_w, x_nu[i_lo:i_hi], t_block, fs_u=fs_mouse)
            y_chunk = sinc_resample(t_w, y_nu[i_lo:i_hi], t_block, fs_u=fs_mouse)
        else:
            x_chunk = np.zeros(AUDIO_BLOCK)
            y_chunk = np.zeros(AUDIO_BLOCK)

        x_chunk = np.clip(x_chunk * AUDIO_GAIN / 127.0, -1.0, 1.0).astype(np.float32)
        y_chunk = np.clip(y_chunk * AUDIO_GAIN / 127.0, -1.0, 1.0).astype(np.float32)
        chunk = np.column_stack([x_chunk, y_chunk])

        try:
            out_q.put(chunk, timeout=chunk_dur * 2)
        except queue.Full:
            pass

        t_out += chunk_dur
        # sleep until the wall clock catches up to t_out + latency
        sleep_for = (t_out + latency) - time.monotonic()
        if sleep_for > 0:
            time.sleep(sleep_for)

# ── helpers ──────────────────────────────────────────────────────────────────

def sinc_resample(t_nu: np.ndarray, x_nu: np.ndarray, t_u: np.ndarray,
                  fs_u: float = None) -> np.ndarray:
    """Resample non-uniformly sampled x_nu at times t_nu onto query times t_u.

    Uses a truncated sinc kernel of half-width SINC_L (2*SINC_L+1 neighbors per
    output sample). np.sinc is the normalized sinc: sinc(x) = sin(πx)/(πx).

    fs_u: sinc bandwidth (Hz). Defaults to the density of t_u, which equals the
    nominal mouse rate when the output grid spans the same window. Pass the nominal
    mouse rate explicitly when t_u is at a different density (e.g. audio blocks).
    """
    if len(t_nu) < 2:
        return np.zeros(len(t_u))
    if fs_u is None:
        fs_u = (len(t_u) - 1) / (t_u[-1] - t_u[0])
    idx  = np.searchsorted(t_nu, t_u)                          # (M,)
    M, N = len(t_u), len(t_nu)
    offsets = np.arange(-SINC_L, SINC_L + 1)                   # (2L+1,)
    raw_idx = idx[:, None] + offsets[None, :]                   # (M, 2L+1)
    valid   = (raw_idx >= 0) & (raw_idx < N)
    nn_idx  = np.clip(raw_idx, 0, N - 1)
    dt      = (t_u[:, None] - t_nu[nn_idx]) * fs_u             # normalized distance
    w       = np.sinc(dt) * valid                               # zero weight outside buffer
    return np.sum(w * x_nu[nn_idx], axis=1)

def _to_db(Sxx: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(Sxx + 1e-12)

def _percentile_clim(db: np.ndarray, lo: float = 5.0, hi: float = 99.5):
    return float(np.percentile(db, lo)), float(np.percentile(db, hi))

# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    # mouse selection
    for k, (label, rate, _) in MOUSE_CONFIGS.items():
        print(f"  [{k}]: {label} ({rate} Hz)")
    try:
        sel = int(input("choose a mouse: "))
    except (ValueError, EOFError):
        sys.exit("Invalid selection.")

    if sel not in MOUSE_CONFIGS:
        sys.exit("Invalid selection.")

    label, fs, grep_name = MOUSE_CONFIGS[sel]
    device = find_device(grep_name)
    if not device:
        sys.exit(f"Mouse not found: {grep_name}\nPlug it in and try again.")
    print(f"Using device: {device}  [{label}  fs={fs} Hz]")

    window_n = fs * WINDOW_SECS
    t0      = time.monotonic()
    buf_t   = deque(np.linspace(t0 - WINDOW_SECS, t0, window_n), maxlen=window_n)
    buf_x   = deque(np.zeros(window_n), maxlen=window_n)
    buf_y   = deque(np.zeros(window_n), maxlen=window_n)
    lock    = threading.Lock()
    stop    = threading.Event()

    # find a sample rate ALSA will accept
    audio_rate = None
    for rate in (48000, 44100, 22050, 16000):
        try:
            probe = sd.OutputStream(samplerate=rate, channels=2, dtype="float32")
            probe.close()
            audio_rate = rate
            break
        except sd.PortAudioError:
            continue
    if audio_rate is None:
        print("Warning: no supported audio rate found — running without audio.")
        audio_rate = fs

    # pre-computed sinc-resampled blocks; callback just copies, never computes
    audio_block_q = queue.Queue(maxsize=8)

    def _audio_callback(outdata, frames, _time, _status):
        try:
            outdata[:] = audio_block_q.get_nowait()
        except queue.Empty:
            outdata[:] = 0  # silence on underrun

    audio_stream = sd.OutputStream(
        samplerate=audio_rate, channels=2, dtype="float32",
        callback=_audio_callback, blocksize=AUDIO_BLOCK,
    )
    audio_stream.start()
    print(f"Audio output: {audio_rate} Hz  sinc-resampled from {fs} Hz mouse data")

    reader = threading.Thread(
        target=_reader, args=(device, buf_t, buf_x, buf_y, lock, stop), daemon=True
    )
    reader.start()

    resampler = threading.Thread(
        target=_audio_resampler,
        args=(buf_t, buf_x, buf_y, lock, audio_block_q, stop, audio_rate, fs),
        daemon=True,
    )
    resampler.start()

    # ── figure layout ────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("#0d0d0d")
    fig.suptitle(f"Live Mouse Spectrogram  —  {label}", color="0.9", fontsize=13)

    # 2-column grid: waveforms left, spectrograms right
    gs_outer = fig.add_gridspec(1, 2, width_ratios=[1, 1.4], wspace=0.35)
    gs_left  = gs_outer[0].subgridspec(2, 1, hspace=0.45)
    gs_right = gs_outer[1].subgridspec(3, 1, hspace=0.5)

    ax_wave_x = fig.add_subplot(gs_left[0])
    ax_wave_y = fig.add_subplot(gs_left[1])
    ax_spec_x   = fig.add_subplot(gs_right[0])
    ax_spec_y   = fig.add_subplot(gs_right[1])
    ax_spec_mag = fig.add_subplot(gs_right[2])

    for ax in (ax_wave_x, ax_wave_y, ax_spec_x, ax_spec_y, ax_spec_mag):
        ax.set_facecolor("#0d0d0d")
        ax.tick_params(colors="0.7")
        for spine in ax.spines.values():
            spine.set_edgecolor("0.3")

    time_vec = np.linspace(-WINDOW_SECS, 0, window_n)

    # X waveform
    (line_x,) = ax_wave_x.plot(time_vec, np.zeros(window_n), color="#00d4ff", lw=0.7)
    ax_wave_x.set_xlim(-WINDOW_SECS, 0)
    ax_wave_x.set_ylim(-130, 130)
    ax_wave_x.set_ylabel("counts", color="0.7", fontsize=8)
    ax_wave_x.set_title("X axis", color="#00d4ff", fontsize=9, pad=3)

    # Y waveform
    (line_y,) = ax_wave_y.plot(time_vec, np.zeros(window_n), color="#ff6b6b", lw=0.7)
    ax_wave_y.set_xlim(-WINDOW_SECS, 0)
    ax_wave_y.set_ylim(-130, 130)
    ax_wave_y.set_ylabel("counts", color="0.7", fontsize=8)
    ax_wave_y.set_xlabel("seconds ago", color="0.7", fontsize=8)
    ax_wave_y.set_title("Y axis", color="#ff6b6b", fontsize=9, pad=3)

    # compute shape of spectrogram images from dummy data
    dummy = np.zeros(window_n)
    f_ax, t_ax, _ = stft(dummy, fs=fs, nperseg=NPERSEG, noverlap=NOVERLAP)
    extent = [-WINDOW_SECS, 0, f_ax[0], f_ax[-1]]

    def _make_im(ax, title, color):
        im = ax.imshow(
            np.full((len(f_ax), len(t_ax)), -120.0),
            aspect="auto", origin="lower",
            extent=extent, cmap="inferno",
            vmin=-100, vmax=0,
        )
        ax.set_ylabel("Hz", color="0.7", fontsize=8)
        ax.set_title(title, color=color, fontsize=9, pad=3)
        cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025)
        cb.set_label("dB", color="0.6", fontsize=7)
        cb.ax.yaxis.set_tick_params(color="0.6", labelcolor="0.6", labelsize=6)
        return im

    im_x   = _make_im(ax_spec_x,   "X spectrogram",        "#00d4ff")
    im_y   = _make_im(ax_spec_y,   "Y spectrogram",        "#ff6b6b")
    im_mag = _make_im(ax_spec_mag, "Magnitude √(X²+Y²)",   "#b8ff6b")
    ax_spec_mag.set_xlabel("seconds ago", color="0.7", fontsize=8)

    fig.subplots_adjust(top=0.93, bottom=0.08, left=0.07, right=0.97)

    # ── animation update ─────────────────────────────────────────────────────
    def update(_frame):
        if stop.is_set():
            plt.close()
            return

        with lock:
            sig_t = np.array(buf_t, dtype=np.float64)
            sig_x = np.array(buf_x, dtype=np.float64)
            sig_y = np.array(buf_y, dtype=np.float64)

        t_u   = np.linspace(sig_t[0], sig_t[-1], window_n)
        sig_x = sinc_resample(sig_t, sig_x, t_u).astype(np.float32)
        sig_y = sinc_resample(sig_t, sig_y, t_u).astype(np.float32)
        sig_mag = np.hypot(sig_x, sig_y)

        # waveforms
        line_x.set_ydata(sig_x)
        line_y.set_ydata(sig_y)
        ylim = (min(-10, float(sig_mag.min()) * 1.2),
                max( 10, float(sig_mag.max()) * 1.2))
        ax_wave_x.set_ylim(*ylim)
        ax_wave_y.set_ylim(*ylim)

        # spectrograms
        _, _, Sxx_x   = stft(sig_x,   fs=fs, nperseg=NPERSEG, noverlap=NOVERLAP)
        _, _, Sxx_y   = stft(sig_y,   fs=fs, nperseg=NPERSEG, noverlap=NOVERLAP)
        _, _, Sxx_mag = stft(sig_mag, fs=fs, nperseg=NPERSEG, noverlap=NOVERLAP)

        db_x   = _to_db(Sxx_x)
        db_y   = _to_db(Sxx_y)
        db_mag = _to_db(Sxx_mag)

        # auto-scale clim from live data percentiles
        vmin, vmax = _percentile_clim(db_mag)

        for im, db in [(im_x, db_x), (im_y, db_y), (im_mag, db_mag)]:
            im.set_data(db)
            im.set_clim(vmin, vmax)

    ani = animation.FuncAnimation(  # noqa: F841  (keep reference alive)
        fig, update, interval=UPDATE_MS, cache_frame_data=False
    )

    try:
        plt.show()
    finally:
        stop.set()
        audio_stream.stop()
        audio_stream.close()


if __name__ == "__main__":
    main()
