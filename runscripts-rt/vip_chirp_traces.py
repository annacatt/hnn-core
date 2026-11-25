"""Chirp recordings of human L2/3 VIP interneurons (Lee, Dalley 2023).

Plots the chirp sweeps extracted from the DANDI 000636 NWB files by
vip_nwb_extract.py (data/lee_dalley/nwb_chirp/<specimen_id>.npz): a
sinusoidal current whose frequency rises during the sweep. From each cell's
voltage response it computes the impedance profile |Z(f)| = |V(f)| / |I(f)|
and a few features, next to the values the authors report in
LeeDalley_ephys_fx.csv (columns *_chirp), so the extraction can be checked:
    low-frequency impedance (mean |Z| up to LOW_F), peak impedance, peak
    (resonance) frequency, peak ratio (peak / low-frequency impedance) and the
    3 dB frequency (highest frequency where |Z| >= peak / sqrt(2)).

A resonance peak (peak ratio > 1) points to currents that oppose slow voltage
changes, such as the h- and M-currents; the T-current can also add to it.

For each cell: figures/vip_chirp_traces/chirp_<specimen_id>.png
If several cells are available: figures/vip_chirp_traces/impedance_all_cells.png
Table of features: data/lee_dalley/results/vip_L23_chirp_features.csv

The impedance assumes a linear (subthreshold) response, so sweeps with
spikes are plotted but left out of the impedance. Only numpy, pandas and
matplotlib are needed. Run it from anywhere, or cell by cell (# %%) in
VS Code / PyCharm / Jupyter.

Feature definitions here are simple and not identical to the IPFX ones used by
the authors (IPFX smooths |Z| differently and uses its own frequency bands);
small differences from the table are expected.
"""

# %% imports, paths, settings
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    RT_DIR = Path(__file__).resolve().parent
except NameError:  # running interactively
    RT_DIR = Path.cwd()

DATA_DIR = RT_DIR / 'data' / 'lee_dalley'
CHIRP_DIR = DATA_DIR / 'nwb_chirp'
OUT_DIR = DATA_DIR / 'results'
FIG_DIR = RT_DIR / 'figures' / 'vip_chirp_traces'
for d in (OUT_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

CELLS = None             # None: every extracted cell; or a list of specimen ids
SPIKE_THRESH = 0.        # mV: sweeps crossing this are left out of |Z|
BAND_FRAC = 0.1          # chirp band: frequencies where |I(f)| > this x max
N_BINS = 40              # log-spaced frequency bins for smoothing |Z|
LOW_F = 1.0              # Hz: low-frequency impedance is the mean up to here

BLUE_RAMP = ['#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281']
INK, GRID, GREY = '#1f1f1d', '#e2e1dc', '#9a9993'

files = sorted(CHIRP_DIR.glob('*.npz'))
if CELLS is not None:
    files = [f for f in files if int(f.stem) in set(CELLS)]
if not files:
    sys.exit(f'No extracted chirps in {CHIRP_DIR}: run vip_nwb_extract.py '
             'first (in an environment with h5py).')


# %% helpers: impedance and features

def impedance(t, v, i, dur):
    """|Z| (MOhm) against frequency (Hz) for one sweep, or the average of
    several (v, i: one row per sweep), over the chirp's frequency band,
    smoothed in log-spaced bins. Returns f, |Z|."""
    v, i = np.atleast_2d(v), np.atleast_2d(i)
    pre = t < 0
    win = (t >= 0) & (t < dur)
    dv = (v - v[:, pre].mean(1, keepdims=True))[:, win].mean(0)
    di = (i - i[:, pre].mean(1, keepdims=True))[:, win].mean(0)
    dt = t[1] - t[0]
    f = np.fft.rfftfreq(len(dv), dt)
    V, I = np.fft.rfft(dv), np.fft.rfft(di)
    band = (np.abs(I) > BAND_FRAC * np.abs(I[1:]).max()) & (f > 0)
    f, z = f[band], np.abs(V[band] / I[band]) * 1e3   # mV/pA = GOhm -> MOhm
    edges = np.geomspace(f.min(), f.max(), N_BINS + 1)
    idx = np.digitize(f, edges[1:-1])
    fb = np.array([np.exp(np.log(f[idx == k]).mean()) for k in range(N_BINS)
                   if (idx == k).any()])
    zb = np.array([z[idx == k].mean() for k in range(N_BINS)
                   if (idx == k).any()])
    return fb, zb


def chirp_features(f, z):
    low = z[f <= LOW_F].mean() if (f <= LOW_F).any() else z[0]
    k = int(np.argmax(z))
    above = np.flatnonzero(z >= z[k] / np.sqrt(2))
    return {'low_freq_impedance': low, 'peak_impedance': z[k],
            'peak_freq': f[k], 'peak_ratio': z[k] / low,
            '3db_freq': f[above.max()], 'f_min': f[0], 'f_max': f[-1]}


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


# %% authors' features, for comparison
fx_path = DATA_DIR / 'LeeDalley_ephys_fx.csv'
fx = pd.read_csv(fx_path).set_index('specimen_id') if fx_path.exists() \
    else pd.DataFrame()
FEATS = ['low_freq_impedance', 'peak_impedance', 'peak_freq', 'peak_ratio',
         '3db_freq']


# %% one figure per cell
rows, profiles = [], []
for path in files:
    d = np.load(path)
    sid = int(d['specimen_id'])
    t, v, i, dur = d['t'], d['v'], d['i'], d['dur']
    spiking = (v > SPIKE_THRESH).any(1)
    good = ~spiking
    title = (f'{sid}  {d["transcriptomic_type"]}  '
             f'(layer {d["layer"]}, {d["condition"]})')

    fig = plt.figure(figsize=(13, 4.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1], height_ratios=[1, 2.5])
    ax_i = fig.add_subplot(gs[0, 0])
    ax_v = fig.add_subplot(gs[1, 0], sharex=ax_i)
    ax_z = fig.add_subplot(gs[:, 1])
    for n in range(len(v)):
        c = BLUE_RAMP[min(n + 1, len(BLUE_RAMP) - 1)] if good[n] else GREY
        lab = f'sweep {d["sweep"][n]}' + ('' if good[n] else ' (spikes)')
        ax_i.plot(t, i[n], color=c, lw=0.4)
        ax_v.plot(t, v[n], color=c, lw=0.4, label=lab)
    ax_i.set_ylabel('I (pA)')
    ax_i.tick_params(labelbottom=False)
    ax_v.set(xlabel='time from chirp onset (s)', ylabel='V (mV)')
    ax_v.legend(fontsize=7, frameon=False, loc='upper right')
    ax_i.set_title(title, loc='left', fontsize=10)

    feats = {}
    if good.any():
        for n in np.flatnonzero(good):           # each sweep, thin
            fn, zn = impedance(t, v[n], i[n], dur[n])
            ax_z.plot(fn, zn, color=BLUE_RAMP[1], lw=0.6, alpha=0.6)
        f, z = impedance(t, v[good], i[good], dur[good].min())
        feats = chirp_features(f, z)
        profiles.append((sid, f, z))
        ax_z.plot(f, z, color=BLUE_RAMP[4], lw=1.8, label='mean of sweeps')
        ax_z.plot(feats['peak_freq'], feats['peak_impedance'], 'o',
                  color=BLUE_RAMP[4], ms=6)
        ax_z.axvline(feats['peak_freq'], color=GREY, lw=0.8, ls='--')
        ax_z.text(0.97, 0.97,
                  f'peak {feats["peak_freq"]:.1f} Hz\n'
                  f'peak ratio {feats["peak_ratio"]:.2f}\n'
                  f'3 dB {feats["3db_freq"]:.1f} Hz',
                  transform=ax_z.transAxes, ha='right', va='top', fontsize=8)
        ax_z.set_xscale('log')
        ax_z.legend(fontsize=7, frameon=False, loc='lower left')
    else:
        ax_z.text(0.5, 0.5, 'every sweep has spikes:\nno impedance',
                  transform=ax_z.transAxes, ha='center', va='center',
                  color=GREY)
    ax_z.set(xlabel='frequency (Hz)', ylabel='|Z| (MOhm)', title='impedance')
    ax_z.title.set_fontsize(10)
    for ax in (ax_i, ax_v, ax_z):
        style(ax)
    fig.savefig(FIG_DIR / f'chirp_{sid}.png', dpi=200)
    plt.show()

    row = {'specimen_id': sid, 'transcriptomic_type': str(d['transcriptomic_type']),
           'layer': str(d['layer']), 'condition': str(d['condition']),
           'n_sweeps': len(v), 'n_used': int(good.sum()), **feats}
    rows.append(row)

    # print next to the authors' values
    print(f'\n{title}: {good.sum()} of {len(v)} sweeps used'
          + (f' ({spiking.sum()} with spikes left out)' if spiking.any() else ''))
    if feats:
        print(f'  {"feature":<22}{"here":>9}{"authors":>9}')
        for k in FEATS:
            ref = fx.at[sid, f'{k}_chirp'] if (sid in fx.index and
                                               f'{k}_chirp' in fx) else np.nan
            print(f'  {k:<22}{feats[k]:>9.2f}{ref:>9.2f}')
        print(f'  (chirp band here: {feats["f_min"]:.2f}-{feats["f_max"]:.1f} Hz)')


# %% all cells together, and the table
table = pd.DataFrame(rows)
table.to_csv(OUT_DIR / 'vip_L23_chirp_features.csv', index=False)
print(f'\nfeatures saved to {OUT_DIR / "vip_L23_chirp_features.csv"}')

if len(profiles) > 1:
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for sid, f, z in profiles:
        axs[0].plot(f, z, color=BLUE_RAMP[2], lw=0.8, alpha=0.7)
        axs[1].plot(f, z / z[f <= LOW_F].mean() if (f <= LOW_F).any()
                    else z / z[0], color=BLUE_RAMP[2], lw=0.8, alpha=0.7)
    axs[0].set(ylabel='|Z| (MOhm)', title=f'impedance, {len(profiles)} cells')
    axs[1].set(ylabel=f'|Z| / |Z| below {LOW_F:g} Hz',
               title='normalised to low-frequency impedance')
    axs[1].axhline(1, color=GREY, lw=0.8, ls='--')
    for ax in axs:
        ax.set(xscale='log', xlabel='frequency (Hz)')
        ax.title.set_fontsize(10)
        style(ax)
    fig.savefig(FIG_DIR / 'impedance_all_cells.png', dpi=200)
    plt.show()

print(f'figures saved in {FIG_DIR}')
