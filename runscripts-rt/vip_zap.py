"""Subthreshold resonance of the VIP cell: small ZAP current on a constant Iapp.

Everything you normally change is in SETTINGS below:
    MODELS     which currents each model has, and how strong
    IAPP       the constant drives (uA/cm2) the ZAP is added to
    ZAP        chirp amplitude, frequency range and duration
    KNOCKOUTS  which currents to remove one at a time, and at which Iapp
    SHOW       open the figures (True) or only save them (False)

Protocol (as in VIPwithT.cpp): constant Iapp + small ZAP. The ZAP is a sine
whose frequency rises exponentially from f0 to f1 (default 0.5 -> 40 Hz in
20 s, the chirp of the Lee, Dalley 2023 recordings). Each run settles for
SETTLE ms at Iapp (slow D and M gates), then records PAD ms before and after
the chirp. |Z(f)| = |V(f)| / |I(f)|. Only subthreshold runs are analysed:
runs with spikes are listed in the table but not plotted.

Resonance: a peak in |Z| above LOW_F (1 Hz) and at least RES_RATIO (5 %)
above the low-frequency impedance. Otherwise |Z| is flat or low-pass, and
the resonance frequency is reported as '-'.

Outputs
    figures/vip_zap/zap_<model>.png          I, V and |Z| for each Iapp
    figures/vip_zap/summary.png              all models: resonance f, peak
                                             ratio and |Z| against voltage
    figures/vip_zap/knockouts_<model>.png    one current removed at a time
    sim_outputs/vip_zap/zap_features.csv     every run's features

Run from a terminal (no windows, figures saved):
    cd runscripts-rt
    MPLBACKEND=Agg python vip_zap.py
or cell by cell (# %%) in PyCharm / VS Code, with SHOW = True.
Each run takes ~10 s (20 s chirp at dt = 0.01 ms).

The model and the helpers (get_vip_cell, run_waveform_clamp, zap_current)
are in vip_cell.py. Mechanisms: compile runscripts-rt/mod once (nrnivmodl);
hnn-core's own mod folder is loaded automatically.
"""

# %% imports and paths
import copy
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from neuron import h

try:
    RT_DIR = Path(__file__).resolve().parent
except NameError:  # running interactively
    RT_DIR = Path.cwd()
sys.path.insert(0, str(RT_DIR))

from vip_cell import (delete_cell, density_to_nA, get_vip_cell,  # noqa: E402
                      run_waveform_clamp, spike_times, zap_current)

FIG_DIR = RT_DIR / 'figures' / 'vip_zap'
OUT_DIR = RT_DIR / 'sim_outputs' / 'vip_zap'
for d in (FIG_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)


# %% SETTINGS ===============================================================

# --- MODELS --------------------------------------------------------------
# Each model lists only what differs from VIPwithT.cpp. Built-in currents
# use the C++ names and units:
#   gna  Na            112.5 mS/cm2       gm   M current       1 mS/cm2
#   gk   delayed-rect.   225 mS/cm2       Pca  T current      80 (x VIParea)
#   gd   D current         3 mS/cm2       gl   leak         0.25 mS/cm2
#   El   leak reversal   -70 mV           Ena, Ek  50, -90 mV
# Set a value to 0 to turn that current off.
#
# 'add' inserts other mechanisms (any compiled in hnn_core/mod or
# runscripts-rt/mod) or changes parameters of the built-in ones, with
# NEURON names and units (gbar in S/cm2 = mS/cm2 x 1e-3):
#   'add': {'<mechanism>': {'<parameter>': value, ...}}
# Some mechanisms from hnn_core/mod:
#   Ih_hay2011       h current         gbar, ehcn (-45 mV)
#   ar               h current (HNN)   gbar, erev (-35 mV)
#   Nap_Et2_hay2011  persistent Na     gbar
#   Im_hay2011       M current (Hay)   gbar
#   K_Pst_hay2011    persistent K      gbar
#   Ca_LVAst_hay2011 T-type Ca         gbar (uses eca; no Ca dynamics here)
# Parameters of the built-in mechanisms, e.g. the D current:
#   'add': {'kd_golomb2007': {'tau_b': 50, 'theta_a': -45}}
# (built-in mechanism names: nas_golomb2007, kdr_golomb2007, kd_golomb2007,
#  km_mccarthy2023, cat_mccarthy2023). Kinetic parameters such as tau_b are
# shared by all cells; they are reset to their defaults after each run.
MODELS = {
    'full model': {},
    'gm = 0, Pca = 20': {'gm': 0, 'Pca': 20},
    # 'full + h': {'add': {'Ih_hay2011': {'gbar': 5e-5}}},
    # 'gm = 0, Pca = 20, + h': {'gm': 0, 'Pca': 20,
    #                           'add': {'Ih_hay2011': {'gbar': 5e-5}}},
}

# --- PROTOCOL --------------------------------------------------------------
IAPP = [0., 1., 2., 3., 4., 5., 5.5]   # uA/cm2, constant drive (0 = rest)
ZAP = {'amp': 5.,        # pA (recordings: 10 pA; keep small = linear)
       'f0': 0.5,        # Hz, start frequency
       'f1': 40.,        # Hz, end frequency
       'dur': 20000.}    # ms
SETTLE = 3000.           # ms at Iapp before recording
PAD = 500.               # ms recorded before and after the chirp
REC_DT = 0.1             # ms, sampling of the recorded traces

# --- KNOCKOUTS -------------------------------------------------------------
# For each model listed in 'iapp': the same ZAP on that Iapp with one current
# removed at a time. 'remove' takes C++ names (gna, gk, gd, gm, Pca) and
# mechanism names from 'add'. Removing a current also moves the voltage.
# Set KNOCKOUTS = None to skip.
KNOCKOUTS = {'iapp': {'full model': 4., 'gm = 0, Pca = 20': 2.},
             'remove': ['gd', 'gm', 'Pca', 'gna']}

# --- ANALYSIS AND OUTPUT ---------------------------------------------------
N_BINS = 40        # log-spaced frequency bins for smoothing |Z|
LOW_F = 1.0        # Hz: low-frequency impedance is the mean |Z| up to here
RES_RATIO = 1.05   # resonance: peak / low-frequency |Z| above this
SHOW = False       # True: open each figure (the script waits until closed)

# =========================================================================


# %% model building

VIP_AREA = 0.00029   # VIParea in VIPwithT.cpp; T-current gbar = Pca * area
CPP_DEFAULTS = {'gna': 112.5, 'gk': 225., 'gd': 3., 'gm': 1., 'Pca': 80.,
                'gl': 0.25, 'El': -70., 'Ena': 50., 'Ek': -90.}
CPP_TO_MECH = {'gna': 'nas_golomb2007', 'gk': 'kdr_golomb2007',
               'gd': 'kd_golomb2007', 'gm': 'km_mccarthy2023',
               'Pca': 'cat_mccarthy2023'}
CURRENT_LABEL = {'gna': 'Na', 'gk': 'Kdr', 'gd': 'D', 'gm': 'M',
                 'Pca': 'T', 'gl': 'leak'}


def cpp_values(spec):
    """C++-style values of a model: the defaults updated by `spec`."""
    unknown = set(spec) - set(CPP_DEFAULTS) - {'add'}
    if unknown:
        raise ValueError(f'unknown model keys {sorted(unknown)}; use '
                         f'{sorted(CPP_DEFAULTS)} or "add"')
    return {**CPP_DEFAULTS, **{k: v for k, v in spec.items() if k != 'add'}}


def build_cell(spec):
    """Build the cell for a model spec. Returns the cell and a list of
    (name, old value) for the shared parameters it changed, to restore."""
    c = cpp_values(spec)
    params = {'soma': {
        'nas_golomb2007': c['gna'] * 1e-3,
        'kdr_golomb2007': c['gk'] * 1e-3,
        'kd_golomb2007': c['gd'] * 1e-3,
        'km_mccarthy2023': c['gm'] * 1e-3,
        'cat_mccarthy2023': c['Pca'] * VIP_AREA * 1e-3,
        'pas': {'g': c['gl'] * 1e-3, 'e': c['El']},
    }}
    cell = get_vip_cell(params, rev={'ena': c['Ena'], 'ek': c['Ek']})
    soma = cell._nrn_sections['soma']
    changed_globals = []
    for mech, mparams in spec.get('add', {}).items():
        if not hasattr(soma(0.5), mech):
            soma.insert(mech)
        for name, value in mparams.items():
            attr = f'{name}_{mech}'
            if hasattr(soma(0.5), attr):          # per-segment (RANGE)
                for seg in soma:
                    setattr(seg, attr, value)
            elif hasattr(h, attr):                # shared (GLOBAL)
                changed_globals.append((attr, getattr(h, attr)))
                setattr(h, attr, value)
            else:
                raise ValueError(f'{mech} has no parameter {name}')
    return cell, changed_globals


def without(spec, current):
    """Copy of a model spec with one current removed."""
    new = copy.deepcopy(spec)
    if current in CPP_TO_MECH:
        new[current] = 0.
    elif current in new.get('add', {}):
        new['add'][current]['gbar'] = 0.
    else:
        raise ValueError(f'cannot remove {current}: use one of '
                         f'{sorted(CPP_TO_MECH)} or a mechanism in "add"')
    return new


def is_absent(spec, current):
    if current in CPP_TO_MECH:
        return cpp_values(spec)[current] == 0
    return spec.get('add', {}).get(current, {}).get('gbar', 0) == 0


# %% simulation and impedance

ONSET = SETTLE + PAD
T_STIM = np.arange(0, ONSET + ZAP['dur'] + PAD + REC_DT, REC_DT)
WAVE = zap_current(T_STIM, ZAP['f0'], ZAP['f1'], ZAP['dur'], ONSET)


def impedance(t, v, i):
    """|Z| (MOhm) against frequency (Hz) over the chirp band, smoothed in
    log-spaced bins (t in ms, v in mV, i in nA)."""
    win = (t >= ONSET) & (t < ONSET + ZAP['dur'])
    dv, di = v[win] - v[win].mean(), i[win] - i[win].mean()
    f = np.fft.rfftfreq(dv.size, (t[1] - t[0]) / 1e3)
    z = np.abs(np.fft.rfft(dv) / np.fft.rfft(di))      # mV/nA = MOhm
    band = (f >= ZAP['f0']) & (f <= ZAP['f1'])
    f, z = f[band], z[band]
    idx = np.digitize(f, np.geomspace(ZAP['f0'], ZAP['f1'], N_BINS + 1)[1:-1])
    keep = [k for k in range(N_BINS) if (idx == k).any()]
    fb = np.array([np.exp(np.log(f[idx == k]).mean()) for k in keep])
    zb = np.array([z[idx == k].mean() for k in keep])
    return fb, zb


def features(f, z):
    """Same definitions as vip_chirp_traces.chirp_features, plus the
    resonance frequency (nan when |Z| is flat or low-pass)."""
    low = z[f <= LOW_F].mean() if (f <= LOW_F).any() else z[0]
    k = int(np.argmax(z))
    above = np.flatnonzero(z >= z[k] / np.sqrt(2))
    ratio = z[k] / low
    resonant = ratio > RES_RATIO and f[k] > LOW_F
    return {'z_low': low, 'z_peak': z[k], 'peak_ratio': ratio,
            'f_res': f[k] if resonant else np.nan,
            'f_3db': f[above.max()]}


def run_zap(spec, iapp):
    """One run: ZAP['amp'] pA ZAP on a constant Iapp (uA/cm2)."""
    cell, changed_globals = build_cell(spec)
    try:
        iapp_nA = density_to_nA(cell._nrn_sections['soma'], iapp)
        t, v, i = run_waveform_clamp(cell, T_STIM,
                                     iapp_nA + ZAP['amp'] * 1e-3 * WAVE,
                                     record_dt=REC_DT)
    finally:
        delete_cell()
        for attr, old in changed_globals:     # restore shared parameters
            setattr(h, attr, old)
    rec = t >= SETTLE
    run = {'iapp': iapp, 'iapp_pA': iapp_nA * 1e3,
           'v': v[(t >= SETTLE) & (t < ONSET)].mean(),
           'n_spikes': len(spike_times(t[rec], v[rec])),
           't': t[rec], 'v_trace': v[rec]}
    if run['n_spikes'] == 0:
        run['f'], run['z'] = impedance(t, v, i)
        run.update(features(run['f'], run['z']))
    return run


def print_table(title, runs, label):
    print(f'\n{title}')
    w = max(10, max(len(r['label']) for r in runs) + 2)
    print(f'{label:>{w}}{"Iapp pA":>9}{"V (mV)":>8}{"|Z|low":>8}{"|Z|pk":>8}'
          f'{"f_res":>7}{"ratio":>7}{"f_3dB":>7}')
    for r in runs:
        head = f'{r["label"]:>{w}}{r["iapp_pA"]:>9.1f}{r["v"]:>8.1f}'
        if r['n_spikes']:
            print(head + f'   {r["n_spikes"]} spikes: not subthreshold')
            continue
        fres = '-' if np.isnan(r['f_res']) else f'{r["f_res"]:.1f}'
        print(head + f'{r["z_low"]:>8.0f}{r["z_peak"]:>8.0f}{fres:>7}'
              f'{r["peak_ratio"]:>7.2f}{r["f_3db"]:>7.1f}')


# %% plotting

BLUE_RAMP = ['#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281', '#0a2c5a']
CATEGORICAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4',
               '#008300', '#6250d6', '#e34948']
INK, GRID = '#1f1f1d', '#e2e1dc'


def ramp(n):
    """n ordered colours, light to dark, from BLUE_RAMP."""
    x = np.linspace(0, len(BLUE_RAMP) - 1, n) if n > 1 else [len(BLUE_RAMP) - 2]
    return [BLUE_RAMP[int(round(k))] for k in x]


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def finish(fig, fname):
    fig.savefig(FIG_DIR / fname, dpi=200)
    if SHOW:
        plt.show()
    plt.close(fig)


def slug(name):
    return ''.join(ch if ch.isalnum() else '_' for ch in name).strip('_')


def plot_runs(runs, colors, title, legend_title, fname):
    """Chirp, voltage and |Z| of the subthreshold runs."""
    keep = [k for k, r in enumerate(runs) if r['n_spikes'] == 0]
    if not keep:
        print(f'{title}: every run spikes, no figure')
        return
    fig = plt.figure(figsize=(13, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1], height_ratios=[1, 2.5])
    ax_i = fig.add_subplot(gs[0, 0])
    ax_v = fig.add_subplot(gs[1, 0], sharex=ax_i)
    ax_z = fig.add_subplot(gs[:, 1])
    for k in keep:
        r, c = runs[k], colors[k]
        ts = (r['t'] - ONSET) / 1e3
        ax_v.plot(ts, r['v_trace'], color=c, lw=0.4)
        ax_z.plot(r['f'], r['z'], color=c, lw=1.6,
                  label=f'{r["label"]}, {r["v"]:.0f} mV')
        if not np.isnan(r['f_res']):
            ax_z.plot(r['f_res'], r['z_peak'], 'o', color=c, ms=6)
    ax_i.plot(ts, ZAP['amp'] * zap_current(r['t'], ZAP['f0'], ZAP['f1'],
                                           ZAP['dur'], ONSET),
              color=INK, lw=0.4)
    ax_i.set_ylabel('I - Iapp (pA)')
    ax_i.tick_params(labelbottom=False)
    ax_i.set_title(f'{title}: ZAP {ZAP["f0"]:g}-{ZAP["f1"]:g} Hz, '
                   f'+-{ZAP["amp"]:g} pA on constant Iapp', loc='left',
                   fontsize=10)
    ax_v.set(xlabel='time from chirp onset (s)', ylabel='V (mV)')
    ax_z.legend(title=legend_title, fontsize=7, title_fontsize=7,
                frameon=False, loc='best')
    ax_z.set(xscale='log', xlabel='frequency (Hz)', ylabel='|Z| (MOhm)')
    ax_z.set_title('impedance (dot: resonance peak)', fontsize=10)
    for ax in (ax_i, ax_v, ax_z):
        style(ax)
    finish(fig, fname)


def plot_summary(results):
    """Resonance frequency, peak ratio and low-frequency |Z| against the
    voltage each Iapp sets, one line per model (subthreshold runs only)."""
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True,
                            constrained_layout=True)
    for (name, runs), c in zip(results.items(), CATEGORICAL):
        sub = [r for r in runs if r['n_spikes'] == 0]
        v = [r['v'] for r in sub]
        axs[0].plot(v, [r['f_res'] for r in sub], 'o-', color=c, lw=2,
                    ms=6, label=name)
        axs[1].plot(v, [r['peak_ratio'] for r in sub], 'o-', color=c, lw=2,
                    ms=6)
        axs[2].plot(v, [r['z_low'] for r in sub], 'o-', color=c, lw=2, ms=6)
    axs[0].set(ylabel='resonance frequency (Hz)',
               title='resonance frequency (none = no point)')
    axs[1].axhline(RES_RATIO, color=INK, lw=0.8, ls='--')
    axs[1].set(ylabel='peak / low-frequency |Z|',
               title='peak ratio (dashed: resonance threshold)')
    axs[2].set(ylabel=f'|Z| below {LOW_F:g} Hz (MOhm)',
               title='low-frequency impedance')
    for ax in axs:
        ax.set_xlabel('V at Iapp (mV)')
        ax.title.set_fontsize(10)
        style(ax)
    axs[0].legend(fontsize=8, frameon=False)
    finish(fig, 'summary.png')


def save_table(rows):
    keys = ['model', 'case', 'iapp', 'iapp_pA', 'v', 'n_spikes', 'z_low',
            'z_peak', 'peak_ratio', 'f_res', 'f_3db']
    path = OUT_DIR / 'zap_features.csv'
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in keys})
    print(f'\nfeatures saved to {path}')


# %% 1. Iapp sweep for every model
results, rows = {}, []
for name, spec in MODELS.items():
    runs = []
    for iapp in IAPP:
        r = run_zap(spec, iapp)
        r.update(model=name, case='sweep', label=f'{iapp:g}')
        runs.append(r)
    results[name] = runs
    rows += runs
    print_table(f'{name}: ZAP {ZAP["amp"]:g} pA, {ZAP["f0"]:g}-'
                f'{ZAP["f1"]:g} Hz', runs, 'Iapp')
    plot_runs(runs, ramp(len(runs)), name, 'Iapp (uA/cm2), V',
              f'zap_{slug(name)}.png')

if results:
    plot_summary(results)

# %% 2. knockouts: one current removed at a time
if KNOCKOUTS:
    for name, iapp in KNOCKOUTS['iapp'].items():
        spec = MODELS[name]
        cases = [('none', spec)] + [
            (f'no {CURRENT_LABEL.get(cur, cur)}', without(spec, cur))
            for cur in KNOCKOUTS['remove'] if not is_absent(spec, cur)]
        runs = []
        for label, s in cases:
            r = run_zap(s, iapp)
            r.update(model=name, case='knockout', label=label)
            runs.append(r)
        rows += runs
        print_table(f'{name}, Iapp = {iapp:g} uA/cm2, one current removed',
                    runs, 'removed')
        plot_runs(runs, [INK] + CATEGORICAL[:len(runs) - 1],
                  f'{name}, Iapp = {iapp:g} uA/cm2', 'removed, V',
                  f'knockouts_{slug(name)}.png')

save_table(rows)
print(f'figures saved in {FIG_DIR}')
