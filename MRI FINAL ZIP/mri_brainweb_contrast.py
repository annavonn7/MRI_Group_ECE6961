#!/usr/bin/env python3
"""Interactive, simplified BrainWeb spin-echo contrast model with gadolinium.

Install: pip install numpy matplotlib nibabel
Run:     python mri_brainweb_contrast.py

Download the BrainWeb *discrete* MINC phantom and set BRAINWEB_MINC below.
Each tissue uses its assigned baseline proton-density, T1, and T2 values;
gadolinium is applied only within a separate central lesion mask. The displayed
signal uses the common short-TE ideal spin-echo approximation, not a complete
MRI acquisition or reconstruction model.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import nibabel as nib
import numpy as np

# Illustrative relaxivities in s^-1 mM^-1. Relaxivity depends on the specific
# Gd agent, field strength, temperature, and local microenvironment.
R1_RELAXIVITY = 4.5
R2_RELAXIVITY = 5.0

DEFAULT_TR_MS = 600.0
DEFAULT_TE_MS = 15.0
MIN_TE_MS = 5.0
SEQUENCE_TIMING_MARGIN_MS = 5.0
MAX_TE_MS = 300.0
N = 128
BRAINWEB_MINC = Path("phantom_1.0mm_normal_crisp.mnc")
SLICE_INDEX = 90
CHESS_PREPARATION_DELAY_MS = 20.0

# BrainWeb discrete-phantom labels with illustrative nominal tissue properties:
# (display name, relative proton density, T1 seconds, T2 seconds). These are
# not quantitative parameter maps supplied by BrainWeb and should not be
# treated as scanner- or subject-specific values.
BRAINWEB_TISSUES = {
    0: ("Background",        0.00, 1.00, 0.001),
    1: ("CSF",               1.00, 4.00, 0.500),
    2: ("Gray matter",       0.86, 1.30, 0.050),
    3: ("White matter",      0.77, 0.83, 0.040),
    4: ("Fat",               0.90, 0.35, 0.060),
    5: ("Muscle",            0.80, 0.90, 0.035),
    6: ("Skin",              0.70, 0.60, 0.030),
    7: ("Skull",             0.05, 0.30, 0.010),
    8: ("Glial matter",      0.85, 1.10, 0.045),
    9: ("Connective tissue", 0.65, 0.90, 0.030),
}


def spin_echo_signal(t1_s, t2_s, tr_ms, te_ms):
    """Return the short-TE ideal spin-echo approximation, per unit proton density.

    It evaluates (1 - exp(-TR/T1)) exp(-TE/T2), assuming ideal 90/180-degree
    pulses, full refocusing of static dephasing, and TE small compared with TR.
    """
    tr_s = tr_ms / 1000
    te_s = te_ms / 1000
    return (1 - np.exp(-tr_s / t1_s)) * np.exp(-te_s / t2_s)


def load_brainweb_slice(filename, output_size, slice_index):
    """Load a BrainWeb axial label slice and resample labels without mixing them."""
    if not filename.is_file():
        raise FileNotFoundError(
            f"Cannot find {filename}. Set BRAINWEB_MINC to your downloaded .mnc file."
        )
    volume = np.asanyarray(nib.load(str(filename)).dataobj)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3-D MINC volume, got shape {volume.shape}")
    if not 0 <= slice_index < volume.shape[0]:
        raise ValueError(
            f"SLICE_INDEX must be between 0 and {volume.shape[0] - 1}."
        )

    # This phantom is expected to store its spatial axes as zspace, yspace,
    # xspace; confirm the orientation with the source metadata if another MINC
    # file is substituted.
    labels_yx = volume[slice_index].astype(np.uint8)

    # For the expected 1-mm phantom (217 x 181 in plane), center-pad the short
    # dimension with background before nearest-neighbor resampling. This
    # preserves labels, but it changes the displayed sampling grid.
    side = max(labels_yx.shape)
    padded = np.zeros((side, side), dtype=np.uint8)
    y0 = (side - labels_yx.shape[0]) // 2
    x0 = (side - labels_yx.shape[1]) // 2
    padded[y0:y0 + labels_yx.shape[0], x0:x0 + labels_yx.shape[1]] = labels_yx
    sample = np.rint(np.linspace(0, side - 1, output_size)).astype(int)
    return padded[np.ix_(sample, sample)]


def brainweb_parameter_maps(labels):
    """Create proton-density, T1 and T2 maps from BrainWeb tissue labels."""
    unknown = set(np.unique(labels)) - set(BRAINWEB_TISSUES)
    if unknown:
        raise ValueError(f"Unknown BrainWeb labels: {sorted(unknown)}")

    rho = np.zeros(labels.shape, dtype=float)
    t1 = np.ones(labels.shape, dtype=float)
    t2 = np.full(labels.shape, 0.001, dtype=float)
    for label, (_, density, tissue_t1, tissue_t2) in BRAINWEB_TISSUES.items():
        mask = labels == label
        rho[mask] = density
        t1[mask] = tissue_t1
        t2[mask] = tissue_t2
    return rho, t1, t2


def create_lesion_mask(shape, fraction=0.15):
    """Return a centered square Boolean mask without changing tissue labels."""
    height, width = shape
    side = max(1, int(round(min(height, width) * fraction)))
    y0 = (height - side) // 2
    x0 = (width - side) // 2
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y0 + side, x0:x0 + side] = True
    return mask


def create_gadolinium_map(shape, lesion_mask, concentration, enabled):
    """Apply the selected mM dose only inside the lesion when enabled."""
    concentration_map = np.zeros(shape, dtype=float)
    if enabled:
        concentration_map[lesion_mask] = concentration
    return concentration_map


def apply_gadolinium_relaxation(t1_baseline, t2_baseline, concentration_map):
    """Apply R1/R2 relaxivity to baseline maps; relaxivities use s^-1 mM^-1."""
    r1 = 1 / t1_baseline + R1_RELAXIVITY * concentration_map
    r2 = 1 / t2_baseline + R2_RELAXIVITY * concentration_map
    return 1 / r1, 1 / r2


def apply_chess_fat_suppression(base_signal, labels, t1_baseline, t2_map,
                                rho, enabled, delay_ms, te_ms):
    """Apply simplified educational CHESS preparation to fat pixels only.

    The ideal selective pulse sets fat Mz to zero and the spoiler removes net
    transverse fat magnetization. After the preparation delay, longitudinal
    magnetization recovers as M0*(1-exp(-delay/T1fat)). This is treated as the
    fat Mz at the next excitation (a simplified single-preparation model); the
    ordinary spin-echo T1 factor is therefore replaced by this recovered Mz,
    rather than multiplied by a second, independent recovery term. Water and
    other tissues retain the ordinary signal calculation. This is not a full
    Bloch or scanner-level CHESS simulation.
    """
    if not enabled:
        return base_signal
    fat_mask = labels == 4
    if np.any(fat_mask):
        fat_t1_s = BRAINWEB_TISSUES[4][2]
        recovered_mz = 1 - np.exp(-(delay_ms / 1000) / fat_t1_s)
        # Replace the ordinary saturation-recovery factor with the prepared
        # Mz fraction; retain the same T2 decay at the spin echo.
        fat_t2_s = t2_map[fat_mask]
        fat_echo_decay = np.exp(-(te_ms / 1000) / fat_t2_s)
        base_signal = base_signal.copy()
        base_signal[fat_mask] = rho[fat_mask] * recovered_mz * fat_echo_decay
    return base_signal


brainweb_labels = load_brainweb_slice(BRAINWEB_MINC, N, SLICE_INDEX)
rho_map, native_t1_map, native_t2_map = brainweb_parameter_maps(brainweb_labels)
lesion_mask = create_lesion_mask(brainweb_labels.shape)
gadolinium_enabled = False
chess_enabled = False

fig, axes = plt.subplots(1, 4, figsize=(19, 6))
plt.subplots_adjust(left=0.055, right=0.985, bottom=0.47, wspace=0.34)
ax_image, ax_t1, ax_t2, ax_signal = axes

recovery_ms = np.linspace(0, 3000, 500)
echo_ms = np.linspace(0, 300, 500)
dose_points = np.linspace(0, 10, 300)

# The signal is normalized: relative PD and both relaxation factors are at most
# one. Keep this 0--1 display range fixed so image contrast changes without
# moving the grayscale colorbar's numeric scale.
signal_image = ax_image.imshow(
    np.zeros_like(rho_map), cmap="gray", origin="upper", vmin=0, vmax=1
)
ax_image.set(
    title=f"BrainWeb spin-echo image (z slice {SLICE_INDEX})",
    xlabel="Horizontal position (pixel)",
    ylabel="Vertical position (pixel)",
)
fig.colorbar(signal_image, ax=ax_image, fraction=.046, pad=.04,
             label="Relative signal")
lesion_outline = ax_image.contour(lesion_mask.astype(float), levels=[0.5], colors=["cyan"], linewidths=1.5)

t1_before_line, = ax_t1.plot([], [], "--", color="gray", label="Before Gd")
t1_after_line, = ax_t1.plot([], [], color="firebrick", lw=2.5, label="With Gd")
t1_tr_marker = ax_t1.axvline(DEFAULT_TR_MS, color="black", lw=1, ls=":", label="TR")
ax_t1.set(title="T1 longitudinal recovery", xlabel="Time after excitation (ms)",
          ylabel="Longitudinal magnetization (relative)", xlim=(0, 3000), ylim=(0, 1.04))
ax_t1.legend(loc="lower right")

t2_before_line, = ax_t2.plot([], [], "--", color="gray", label="Before Gd")
t2_after_line, = ax_t2.plot([], [], color="steelblue", lw=2.5, label="With Gd")
t2_te_marker = ax_t2.axvline(DEFAULT_TE_MS, color="black", lw=1, ls=":", label="TE")
ax_t2.set(title="T2 transverse decay", xlabel="Echo time (ms)",
          ylabel="Transverse magnetization (relative)", xlim=(0, 300), ylim=(0, 1.04))
ax_t2.legend(loc="upper right")

signal_line, = ax_signal.plot([], [], color="forestgreen", lw=2.5)
marker, = ax_signal.plot([], [], "o", color="darkorange", ms=9)
ax_signal.set(title="Spin-echo signal", xlabel="Local gadolinium concentration (mM)",
              ylabel="Relative signal", xlim=(0, 10), ylim=(0, 1.05))
info = ax_signal.text(0.03, 0.97, "", transform=ax_signal.transAxes, va="top",
                      bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9})

# Each material retains its assigned baseline map. Gadolinium is restricted to
# the lesion map, and CHESS affects fat only. TR and TE are global settings.
class TimingSlider(Slider):
    """Clamp user interaction to the other timing slider without moving it."""

    def _value_in_bounds(self, value):
        value = super()._value_in_bounds(value)
        if value is None:
            return None
        if getattr(self, "other_timing", None) is not None:
            if self.is_tr:
                minimum = self.other_timing.val + SEQUENCE_TIMING_MARGIN_MS
                minimum = self.valmin + np.ceil((minimum - self.valmin) / self.valstep) * self.valstep
                value = max(value, minimum)
            else:
                maximum = self.other_timing.val - SEQUENCE_TIMING_MARGIN_MS
                maximum = self.valmin + np.floor((maximum - self.valmin) / self.valstep) * self.valstep
                value = min(value, maximum)
        return value


dose_slider = Slider(fig.add_axes([0.19, 0.38, 0.62, 0.022]),
                     "Local Gd concentration (mM)", 0, 10, valinit=1.0, valstep=0.05)
tr_slider = TimingSlider(fig.add_axes([0.19, 0.335, 0.62, 0.022]),
                   "TR (ms)", 50, 3000, valinit=DEFAULT_TR_MS, valstep=10)
te_slider = TimingSlider(fig.add_axes([0.19, 0.29, 0.62, 0.022]),
                   "TE (ms)", MIN_TE_MS, MAX_TE_MS,
                   valinit=DEFAULT_TE_MS, valstep=1)
tr_slider.other_timing, tr_slider.is_tr = te_slider, True
te_slider.other_timing, te_slider.is_tr = tr_slider, False
reset_button = Button(fig.add_axes([0.43, 0.20, 0.14, 0.045]), "Reset")
gadolinium_button = Button(fig.add_axes([0.08, 0.20, 0.24, 0.045]), "Gadolinium: OFF")
chess_button = Button(fig.add_axes([0.68, 0.20, 0.24, 0.045]), "CHESS Fat Suppression: OFF")
chess_delay_slider = Slider(fig.add_axes([0.19, 0.245, 0.62, 0.022]), "CHESS preparation delay (ms)", 0, 100, valinit=CHESS_PREPARATION_DELAY_MS, valstep=1)
sequence_mode = "Custom settings"
applying_preset = False
mode_text = fig.text(0.5, 0.165, "Custom settings | TR = 600 ms | TE = 15 ms",
                     ha="center", va="center", fontsize=10)
t1_preset_button = Button(fig.add_axes([0.35, 0.115, 0.14, 0.045]), "T1-Weighted")
t2_preset_button = Button(fig.add_axes([0.52, 0.115, 0.14, 0.045]), "T2-Weighted")


def update(_=None):
    concentration = dose_slider.val
    # Use gray matter only as a fixed reference for the relaxation and signal
    # plots; the image calculation below applies Gd to every tissue label.
    _, _, baseline_t1_s, baseline_t2_s = BRAINWEB_TISSUES[2]
    tr_ms = tr_slider.val
    te_ms = te_slider.val
    mode_text.set_text(
        f"{sequence_mode} | TR = {tr_ms:.0f} ms | TE = {te_ms:.0f} ms"
    )

    baseline_r1 = 1 / baseline_t1_s
    baseline_r2 = 1 / baseline_t2_s
    t1_after_s = 1 / (baseline_r1 + R1_RELAXIVITY * concentration)
    t2_after_s = 1 / (baseline_r2 + R2_RELAXIVITY * concentration)

    # The curves show normalized Bloch relaxation for the selected tissue.
    t1_before_line.set_data(recovery_ms, 1 - np.exp(-(recovery_ms / 1000) / baseline_t1_s))
    t1_after_line.set_data(recovery_ms, 1 - np.exp(-(recovery_ms / 1000) / t1_after_s))
    t1_tr_marker.set_xdata([tr_ms, tr_ms])
    t2_before_line.set_data(echo_ms, np.exp(-(echo_ms / 1000) / baseline_t2_s))
    t2_after_line.set_data(echo_ms, np.exp(-(echo_ms / 1000) / t2_after_s))
    t2_te_marker.set_xdata([te_ms, te_ms])

    t1_curve_s = 1 / (baseline_r1 + R1_RELAXIVITY * dose_points)
    t2_curve_s = 1 / (baseline_r2 + R2_RELAXIVITY * dose_points)
    signal_curve = spin_echo_signal(t1_curve_s, t2_curve_s, tr_ms, te_ms)
    current_signal = spin_echo_signal(t1_after_s, t2_after_s, tr_ms, te_ms)
    signal_line.set_data(dose_points, signal_curve)
    marker.set_data([concentration], [current_signal])
    ax_signal.set_title(
        f"Spin-echo signal: gray-matter reference (TR={tr_ms:.0f} ms, TE={te_ms:.0f} ms)"
    )

    concentration_map = create_gadolinium_map(brainweb_labels.shape, lesion_mask, concentration, gadolinium_enabled)
    t1_map, t2_map = apply_gadolinium_relaxation(native_t1_map, native_t2_map, concentration_map)
    image = rho_map * spin_echo_signal(t1_map, t2_map, tr_ms, te_ms)
    image = apply_chess_fat_suppression(image, brainweb_labels, native_t1_map, t2_map,
                                        rho_map, chess_enabled, chess_delay_slider.val, te_ms)
    signal_image.set_data(image)
    gadolinium_button.label.set_text(f"Gadolinium: {'ON' if gadolinium_enabled else 'OFF'}")
    chess_button.label.set_text(f"CHESS Fat Suppression: {'ON' if chess_enabled else 'OFF'}")
    ax_image.set_title(f"BrainWeb spin-echo image: localized Gd / educational CHESS\n(z slice {SLICE_INDEX})")

    info.set_text(f"Lesion Gd: {concentration if gadolinium_enabled else 0:.2f} mM\n"
                  f"CHESS: {'ON' if chess_enabled else 'OFF'}\n"
                  "Plot reference: gray matter\n"
                  f"Effective T1: {t1_after_s * 1000:.0f} ms\n"
                  f"Effective T2: {t2_after_s * 1000:.1f} ms\n"
                  f"Reference signal: {current_signal:.3f}")
    fig.canvas.draw_idle()


def reset(_):
    global applying_preset, sequence_mode
    # Put TE back first so the timing constraint cannot clamp the default TR.
    # Setting sliders directly also works when they already equal the T1
    # preset; in that case Matplotlib emits no value-changed event.
    applying_preset = True
    try:
        dose_slider.reset()
        chess_delay_slider.reset()
        te_slider.set_val(DEFAULT_TE_MS)
        tr_slider.set_val(DEFAULT_TR_MS)
        sequence_mode = "Custom settings"
    finally:
        applying_preset = False
    update()


for slider in (dose_slider, tr_slider, te_slider, chess_delay_slider):
    slider.on_changed(update)


def mark_custom(_=None):
    global sequence_mode
    if not applying_preset:
        sequence_mode = "Custom settings"
        update()


def set_preset(mode, tr_ms, te_ms):
    """Set the existing timing sliders in an order that respects TE < TR."""
    global applying_preset, sequence_mode
    applying_preset = True
    try:
        if mode == "T1-weighted preset":
            te_slider.set_val(te_ms)
            tr_slider.set_val(tr_ms)
        else:
            tr_slider.set_val(tr_ms)
            te_slider.set_val(te_ms)
        sequence_mode = mode
    finally:
        applying_preset = False
    update()


def choose_t1_preset(_):
    set_preset("T1-weighted preset", 600, 15)


def choose_t2_preset(_):
    set_preset("T2-weighted preset", 3000, 100)


tr_slider.on_changed(mark_custom)
te_slider.on_changed(mark_custom)
t1_preset_button.on_clicked(choose_t1_preset)
t2_preset_button.on_clicked(choose_t2_preset)
def toggle_gadolinium(_):
    global gadolinium_enabled
    gadolinium_enabled = not gadolinium_enabled
    update()

def toggle_chess(_):
    global chess_enabled
    chess_enabled = not chess_enabled
    update()

reset_button.on_clicked(reset)
gadolinium_button.on_clicked(toggle_gadolinium)
chess_button.on_clicked(toggle_chess)
update()
plt.show()
