#!/usr/bin/env python3
"""
Real-time spectrogram using the Linux evdev interface (/dev/input/eventX).

Unlike spectrogram.py (which reads /dev/input/mouseX and only gets packets on
movement), the event device receives a SYN_REPORT every polling cycle even when
the mouse is stationary, giving a true constant-rate stream at the mouse's full
polling frequency (8 kHz for the Razer Viper 8KHz).

Each SYN_REPORT boundary produces one (dx, dy) sample — (0, 0) when still.

Run with:  sudo python3 spectrogram_event.py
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

# ── configuration ─────────────────────────────────────────────────────────────

WINDOW_SECS  = 4
NPERSEG      = 512
NOVERLAP     = 448
UPDATE_MS    = 80
RATE_INTERVAL = 1.0   # seconds between sampling-rate reports
AUDIO_GAIN    = 20.0  # amplify tiny mouse jitter to audible level

MOUSE_CONFIGS = {
    0: ("Razer Viper 8KHz",   8000, '"Razer Razer Viper 8KHz"'),
    1: ("Logitech G502 1KHz", 1000, '"Logitech G502 HERO Gaming Mouse"'),
}

# ── Linux input_event constants ───────────────────────────────────────────────
# struct input_event { struct timeval time; __u16 type; __u16 code; __s32 value; }
# On 64-bit Linux: timeval = 2×int64 = 16 bytes → total 24 bytes
EVENT_FMT  = "llHHi"
EVENT_SIZE = struct.calcsize(EVENT_FMT)   # 24

EV_SYN, EV_REL      = 0, 2
SYN_REPORT           = 0
REL_X, REL_Y        = 0, 1

# ── device detection ─────────────────────────────────────────────────────────

def find_event_device(grep_name: str) -> str:
    # same Handlers= line as mouse device, but extract eventX instead of mouseX
    cmd = (
        "cat /proc/bus/input/devices"
        f" | grep -A5 -ne {grep_name}"
        "  | sed '/Handlers=.*mouse[0-9]/!d'"
        r" | sed -E 's/.*(event[0-9]+).*/\1/'"
    )
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    return f"/dev/input/{out}" if out else ""

# ── background reader thread ──────────────────────────────────────────────────

def _reader(path: str,
            buf_x: deque, buf_y: deque,
            audio_q: queue.Queue,
            lock: threading.Lock,
            stop: threading.Event) -> None:
    try:
        with open(path, "rb") as f:
            dx = dy = 0
            count      = 0
            measured_hz = 0.0
            window_end = time.monotonic() + RATE_INTERVAL

            while not stop.is_set():
                raw = f.read(EVENT_SIZE)
                if len(raw) < EVENT_SIZE:
                    continue

                _tv_sec, _tv_usec, ev_type, ev_code, ev_value = struct.unpack(EVENT_FMT, raw)

                if ev_type == EV_REL:
                    if ev_code == REL_X:
                        dx = ev_value
                    elif ev_code == REL_Y:
                        dy = ev_value

                elif ev_type == EV_SYN and ev_code == SYN_REPORT:
                    # one complete sample at the polling rate
                    with lock:
                        buf_x.append(float(dx))
                        buf_y.append(float(dy))

                    sample = (
                        float(np.clip(dx * AUDIO_GAIN / 127.0, -1.0, 1.0)),
                        float(np.clip(dy * AUDIO_GAIN / 127.0, -1.0, 1.0)),
                    )
                    try:
                        audio_q.put_nowait(sample)
                    except queue.Full:
                        try:
                            audio_q.get_nowait()
                        except queue.Empty:
                            pass
                        audio_q.put_nowait(sample)

                    count += 1
                    now = time.monotonic()
                    if now >= window_end:
                        elapsed     = now - (window_end - RATE_INTERVAL)
                        measured_hz = count / elapsed
                        count       = 0
                        window_end  = now + RATE_INTERVAL

                    print(
                        f"\rx={dx:+4d}  y={dy:+4d}   fs={measured_hz:6.0f} Hz",
                        end="", flush=True,
                    )
                    dx = dy = 0   # reset accumulators for next cycle

    except PermissionError:
        print(f"\nPermission denied on {path} — run with sudo.", file=sys.stderr)
        stop.set()
    except Exception as exc:
        print(f"\nReader error: {exc}", file=sys.stderr)
        stop.set()

# ── helpers ───────────────────────────────────────────────────────────────────

def _to_db(Sxx: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(Sxx + 1e-12)

def _percentile_clim(db: np.ndarray, lo: float = 5.0, hi: float = 99.5):
    return float(np.percentile(db, lo)), float(np.percentile(db, hi))

# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    for k, (label, rate, _) in MOUSE_CONFIGS.items():
        print(f"  [{k}]: {label} ({rate} Hz)")
    try:
        sel = int(input("choose a mouse: "))
    except (ValueError, EOFError):
        sys.exit("Invalid selection.")

    if sel not in MOUSE_CONFIGS:
        sys.exit("Invalid selection.")

    label, fs, grep_name = MOUSE_CONFIGS[sel]
    device = find_event_device(grep_name)
    if not device:
        sys.exit(f"Event device not found for: {grep_name}\nPlug it in and try again.")
    print(f"Using device: {device}  [{label}  fs={fs} Hz]")

    window_n = fs * WINDOW_SECS
    buf_x   = deque(np.zeros(window_n), maxlen=window_n)
    buf_y   = deque(np.zeros(window_n), maxlen=window_n)
    audio_q = queue.Queue(maxsize=fs * 2)
    lock    = threading.Lock()
    stop    = threading.Event()

    # find a sample rate ALSA will accept, then upsample mouse→audio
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

    _state = {"phase": 0.0, "last": (0.0, 0.0)}
    _phase_inc = fs / audio_rate

    def _audio_callback(outdata, frames, _time, _status):
        for i in range(frames):
            _state["phase"] += _phase_inc
            while _state["phase"] >= 1.0:
                try:
                    _state["last"] = audio_q.get_nowait()
                except queue.Empty:
                    pass
                _state["phase"] -= 1.0
            outdata[i, 0] = _state["last"][0]   # left  = X axis
            outdata[i, 1] = _state["last"][1]   # right = Y axis

    audio_stream = sd.OutputStream(
        samplerate=audio_rate, channels=2, dtype="float32",
        callback=_audio_callback, blocksize=256,
    )
    audio_stream.start()
    print(f"Audio output: {audio_rate} Hz (upsampled from {fs} Hz)")

    reader = threading.Thread(
        target=_reader, args=(device, buf_x, buf_y, audio_q, lock, stop), daemon=True
    )
    reader.start()

    # ── figure layout ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(
        4, 1, figsize=(13, 9),
        gridspec_kw={"height_ratios": [1, 2, 2, 2]}
    )
    fig.patch.set_facecolor("#0d0d0d")
    for ax in axes:
        ax.set_facecolor("#0d0d0d")
        ax.tick_params(colors="0.7")
        for spine in ax.spines.values():
            spine.set_edgecolor("0.3")

    fig.suptitle(f"Live Mouse Spectrogram (evdev)  —  {label}", color="0.9", fontsize=13)

    time_vec = np.linspace(-WINDOW_SECS, 0, window_n)

    ax_wave = axes[0]
    (line_x,) = ax_wave.plot(time_vec, np.zeros(window_n), color="#00d4ff", lw=0.6, label="X")
    (line_y,) = ax_wave.plot(time_vec, np.zeros(window_n), color="#ff6b6b", lw=0.6, label="Y", alpha=0.8)
    ax_wave.set_xlim(-WINDOW_SECS, 0)
    ax_wave.set_ylim(-10, 10)
    ax_wave.set_ylabel("counts", color="0.7", fontsize=8)
    ax_wave.legend(loc="upper left", fontsize=7, framealpha=0.3, labelcolor="0.8")
    ax_wave.set_title("Waveform", color="0.7", fontsize=9, pad=2)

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
        ax.set_title(title, color=color, fontsize=9, pad=2)
        cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025)
        cb.set_label("dB", color="0.6", fontsize=7)
        cb.ax.yaxis.set_tick_params(color="0.6", labelcolor="0.6", labelsize=6)
        return im

    im_x   = _make_im(axes[1], "X axis",                   "#00d4ff")
    im_y   = _make_im(axes[2], "Y axis",                   "#ff6b6b")
    im_mag = _make_im(axes[3], "Magnitude √(X²+Y²)",       "#b8ff6b")
    axes[3].set_xlabel("seconds ago", color="0.7", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # ── animation update ──────────────────────────────────────────────────────
    def update(_frame):
        if stop.is_set():
            plt.close()
            return

        with lock:
            sig_x = np.array(buf_x, dtype=np.float32)
            sig_y = np.array(buf_y, dtype=np.float32)

        sig_mag = np.hypot(sig_x, sig_y)

        line_x.set_ydata(sig_x)
        line_y.set_ydata(sig_y)
        peak = max(10.0, float(np.abs(sig_mag).max()) * 1.2)
        ax_wave.set_ylim(-peak, peak)

        _, _, Sxx_x   = stft(sig_x,   fs=fs, nperseg=NPERSEG, noverlap=NOVERLAP)
        _, _, Sxx_y   = stft(sig_y,   fs=fs, nperseg=NPERSEG, noverlap=NOVERLAP)
        _, _, Sxx_mag = stft(sig_mag, fs=fs, nperseg=NPERSEG, noverlap=NOVERLAP)

        db_x   = _to_db(Sxx_x)
        db_y   = _to_db(Sxx_y)
        db_mag = _to_db(Sxx_mag)

        vmin, vmax = _percentile_clim(db_mag)
        for im, db in [(im_x, db_x), (im_y, db_y), (im_mag, db_mag)]:
            im.set_data(db)
            im.set_clim(vmin, vmax)

    ani = animation.FuncAnimation(  # noqa: F841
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
