"""Simulate single VIP interneuron

Protocols: 1. constant drive, 2. resting potential, 3. current steps (f-I),
4. small ZAP (chirp) current on a constant Iapp -> subthreshold impedance
|Z(f)| and resonance, for the full model and a variant (gm = 0, Pca = 20),
and with single currents removed.

The model (parameters, mechanisms, helpers) is defined in vip_cell.py, a
NEURON's version of VIPwithT.cpp (C++ Michelle's code). See compare_cpp_neuron.py for the direct
comparison with the C++ code.

To compile the new mechanisms once before running:
    cd runscripts-rt/mod
    nrnivmodl

"""

# %% imports and paths
import copy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    RT_DIR = Path(__file__).resolve().parent
except NameError:  # running interactively
    RT_DIR = Path.cwd()
sys.path.insert(0, str(RT_DIR))

from vip_cell import (IAPP_CPP, delete_cell, density_to_nA,  # noqa: E402
                      get_vip_cell, run_current_clamp,
                      run_waveform_clamp, spike_times, vip_params,
                      zap_current)

FIG_DIR = RT_DIR / 'figures' / 'vip_single_cell'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# %% 1. constant drive for 5 s (the C++ run uses IAPP_CPP = 9.8 uA/cm2)
IAPP = IAPP_CPP   # uA/cm2; change to try another drive
cell = get_vip_cell()
soma = cell._nrn_sections['soma']
amp = density_to_nA(soma, IAPP)
t, v = run_current_clamp(cell, amp, delay=0, dur=1e9, tstop=5000)
spk = spike_times(t, v)
delete_cell()

print(f'Iapp = {IAPP} uA/cm2 -> {amp:.4f} nA')
if len(spk):
    print(f'first spike: {spk[0]:.1f} ms, '
          f'{len(spk)} spikes, mean rate after onset '
          f'{(len(spk) - 1) / (spk[-1] - spk[0]) * 1e3:.1f} Hz')
else:
    print('no spikes')

fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
ax.plot(t, v, 'k', lw=0.6)
ax.set(xlabel='time (ms)', ylabel='V (mV)',
       title=f'VIP cell, constant Iapp = {IAPP} uA/cm2')
fig.savefig(FIG_DIR / f'constant_drive_Iapp{IAPP:g}.png', dpi=150)
plt.show()

# %% 2. resting membrane potential (no drive)
cell = get_vip_cell()
t, v = run_current_clamp(cell, 0., delay=0, dur=0, tstop=2000)
delete_cell()
print(f'RMP: {v[-1]:.2f} mV')

# %% 3. current steps (f-I curve)
# Steps are given as densities so they compare directly with the C++ Iapp.
# The D current makes this cell delay its first spike by up to seconds, so
# the steps are long.
step_densities = np.arange(0, 14.1, 1.0)   # uA/cm2
delay, dur = 200., 3000.
rates, first_spk = [], []
traces = {}
for i_d in step_densities:
    cell = get_vip_cell()
    soma = cell._nrn_sections['soma']
    t, v = run_current_clamp(cell, density_to_nA(soma, i_d),
                             delay=delay, dur=dur, tstop=delay + dur + 100)
    delete_cell()
    spk = spike_times(t, v)
    spk = spk[(spk >= delay) & (spk <= delay + dur)]
    rates.append(len(spk) / dur * 1e3)
    first_spk.append(spk[0] - delay if len(spk) else np.nan)
    traces[i_d] = (t, v)

fig, axs = plt.subplots(1, 3, figsize=(11, 3), constrained_layout=True)
for offset, i_d in enumerate((8., 10., 13.)):   # around threshold
    t_i, v_i = traces[i_d]
    axs[0].plot(t_i, v_i + 140 * offset, lw=0.6, label=f'{i_d:g}')
axs[0].set(xlabel='time (ms)', ylabel='V (mV, offset)',
           xlim=(delay - 50, delay + 400), yticks=[])
axs[0].legend(title='uA/cm2', fontsize=7)
axs[1].plot(step_densities, rates, 'o-k')
axs[1].set(xlabel='I (uA/cm2)', ylabel='rate (Hz)', title='f-I')
axs[2].plot(step_densities, first_spk, 'o-k')
axs[2].set(xlabel='I (uA/cm2)', ylabel='latency (ms)',
           title='first-spike latency')
fig.savefig(FIG_DIR / 'current_steps.png', dpi=150)
plt.show()

# %% 4. ZAP current: subthreshold impedance and resonance
# As in VIPwithT.cpp: a constant applied current Iapp (uA/cm2) plus a small
# ZAP current on top. The ZAP is a sine whose frequency rises exponentially
# from 0.5 to 40 Hz in 20 s (the chirp of the Lee, Dalley 2023 recordings).
# |Z(f)| = |V(f)| / |I(f)|; a peak above the low-frequency impedance (peak
# ratio > 1) is subthreshold resonance.
#
# ZAP amplitude: ZAP_AMP = 5 pA (~0.4 uA/cm2), small enough that the
# response is linear in both models (|Z| is the same at 2 pA; at 10 pA the
# gm = 0 variant becomes nonlinear near threshold). The ZAP in
# VIPwithT.cpp is 0.002 uA/cm2 (~0.025 pA, a ~0.01 mV response) and is
# commented out there; its frequency also falls (~360 -> 0.1 Hz in 5 s).
#
# Iapp = 0 is rest. Each run first settles for ZAP_SETTLE ms at Iapp (the
# D and M currents are slow), then records ZAP_PAD ms before and after the
# chirp. Only subthreshold runs are analysed: runs with spikes are listed in
# the printed table and left out of the figures.
#
# Models (ZAP_MODELS, below): which currents are on is set there, one line
# per current. Defaults: the full model, and a variant with no M-current and
# Pca = 20 instead of 80 (T-current at a quarter), D-current unchanged.


def with_gbar(params, **gbar):
    """Copy of a parameter dict with some soma gbar values replaced."""
    new = copy.deepcopy(params)
    new['soma'].update(gbar)
    return new


# --- MODELS: turn currents on and off here --------------------------------
# One entry per model, one line per current. The value is the maximal
# conductance gbar in S/cm2 (VIPwithT.cpp value x 1e-3); set it to 0 to turn
# that current off. Leak (pas) is always on. Add, remove or rename entries
# freely: each model gets its own figure.
VIP_AREA = 0.00029   # VIParea in VIPwithT.cpp; T-current gbar = Pca * VIParea
ZAP_MODELS = {
    'full model': with_gbar(
        vip_params,
        nas_golomb2007=0.1125,                 # Na,  gna = 112.5 mS/cm2
        kdr_golomb2007=0.225,                  # Kdr, gk  = 225 mS/cm2
        kd_golomb2007=0.003,                   # D,   gd  = 3 mS/cm2
        km_mccarthy2023=0.001,                 # M,   gm  = 1 mS/cm2
        cat_mccarthy2023=80 * VIP_AREA * 1e-3,  # T,   Pca = 80
    ),
    'gm = 0, Pca = 20': with_gbar(
        vip_params,
        nas_golomb2007=0.1125,                 # Na
        kdr_golomb2007=0.225,                  # Kdr
        kd_golomb2007=0.003,                   # D
        km_mccarthy2023=0.,                    # M   OFF
        cat_mccarthy2023=20 * VIP_AREA * 1e-3,  # T,  Pca = 20
    ),
}
# ---------------------------------------------------------------------------
ZAP_IAPP = [0., 1., 2., 3., 4., 5., 5.5]   # uA/cm2, constant drive
ZAP_AMP = 5.            # pA, chirp amplitude (recordings: 10 pA)
ZAP_F0, ZAP_F1 = 0.5, 40.   # Hz
ZAP_DUR = 20000.        # ms
ZAP_SETTLE = 3000.      # ms at Iapp before recording (slow D, M gates)
ZAP_PAD = 500.          # ms recorded before and after the chirp
ZAP_REC_DT = 0.1        # ms, sampling of the recorded traces (10 kHz)
N_BINS, LOW_F = 40, 1.0  # |Z| smoothing bins; low-frequency limit (Hz)
RES_RATIO = 1.05        # resonance: peak ratio above this, at f_pk > LOW_F

BLUE_RAMP = ['#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281', '#0a2c5a']
CATEGORICAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
INK, GRID, GREY = '#1f1f1d', '#e2e1dc', '#9a9993'


def zap_impedance(t, v, i, onset, dur, f0=ZAP_F0, f1=ZAP_F1):
    """|Z| (MOhm) against frequency (Hz) over the chirp band, smoothed in
    log-spaced bins (t in ms, v in mV, i in nA)."""
    win = (t >= onset) & (t < onset + dur)
    dv, di = v[win] - v[win].mean(), i[win] - i[win].mean()
    f = np.fft.rfftfreq(dv.size, (t[1] - t[0]) / 1e3)
    z = np.abs(np.fft.rfft(dv) / np.fft.rfft(di))     # mV/nA = MOhm
    band = (f >= f0) & (f <= f1)
    f, z = f[band], z[band]
    idx = np.digitize(f, np.geomspace(f0, f1, N_BINS + 1)[1:-1])
    keep = [k for k in range(N_BINS) if (idx == k).any()]
    fb = np.array([np.exp(np.log(f[idx == k]).mean()) for k in keep])
    zb = np.array([z[idx == k].mean() for k in keep])
    return fb, zb


def zap_features(f, z):
    """Same definitions as vip_chirp_traces.chirp_features."""
    low = z[f <= LOW_F].mean() if (f <= LOW_F).any() else z[0]
    k = int(np.argmax(z))
    above = np.flatnonzero(z >= z[k] / np.sqrt(2))
    return {'low_freq_impedance': low, 'peak_impedance': z[k],
            'peak_freq': f[k], 'peak_ratio': z[k] / low,
            '3db_freq': f[above.max()]}


ZAP_ONSET = ZAP_SETTLE + ZAP_PAD
ZAP_T = np.arange(0, ZAP_ONSET + ZAP_DUR + ZAP_PAD + ZAP_REC_DT, ZAP_REC_DT)
ZAP_WAVE = zap_current(ZAP_T, ZAP_F0, ZAP_F1, ZAP_DUR, ZAP_ONSET)


def run_zap(params, iapp):
    """ZAP of ZAP_AMP pA on top of a constant Iapp (uA/cm2)."""
    cell = get_vip_cell(params)
    iapp_nA = density_to_nA(cell._nrn_sections['soma'], iapp)
    t, v, i = run_waveform_clamp(cell, ZAP_T,
                                 iapp_nA + ZAP_AMP * 1e-3 * ZAP_WAVE,
                                 record_dt=ZAP_REC_DT)
    delete_cell()
    rec = t >= ZAP_SETTLE
    run = {'iapp': iapp, 'iapp_pA': iapp_nA * 1e3,
           't': t[rec], 'v': v[rec], 'i': i[rec],
           'v_rest': v[(t >= ZAP_SETTLE) & (t < ZAP_ONSET)].mean(),
           'n_spikes': len(spike_times(t[rec], v[rec]))}
    if run['n_spikes'] == 0:
        run['f'], run['z'] = zap_impedance(t, v, i, ZAP_ONSET, ZAP_DUR)
        run.update(zap_features(run['f'], run['z']))
    return run


def is_resonant(r):
    """A peak inside the band (not at its low edge), clearly above the
    low-frequency impedance. Otherwise |Z| is flat or low-pass."""
    return (r['n_spikes'] == 0 and r['peak_ratio'] > RES_RATIO
            and r['peak_freq'] > LOW_F)


def print_zap(runs, label_key='iapp', label_fmt='{:>9g}'):
    """Table of features; f_res is the resonance frequency, '-' when |Z| is
    flat or low-pass (see is_resonant)."""
    print(f'{label_key:>9}{"Iapp pA":>9}{"V (mV)":>8}{"|Z|low":>8}'
          f'{"|Z|pk":>8}{"f_res":>7}{"ratio":>7}{"f_3dB":>7}')
    for r in runs:
        head = (label_fmt.format(r[label_key]) + f'{r["iapp_pA"]:>9.1f}'
                f'{r["v_rest"]:>8.1f}')
        if r['n_spikes']:
            print(head + f'   {r["n_spikes"]} spikes: not subthreshold')
        else:
            print(head + f'{r["low_freq_impedance"]:>8.0f}'
                  f'{r["peak_impedance"]:>8.0f}'
                  + (f'{r["peak_freq"]:>7.1f}' if is_resonant(r)
                     else f'{"-":>7}')
                  + f'{r["peak_ratio"]:>7.2f}{r["3db_freq"]:>7.1f}')


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def plot_zap(runs, title, fname, colors, labels, legend_title):
    """Chirp current, voltage traces and |Z| for the subthreshold runs."""
    keep = [k for k, r in enumerate(runs) if r['n_spikes'] == 0]
    if not keep:
        print(f'{title}: every run spikes, no figure')
        return
    fig = plt.figure(figsize=(13, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1],
                          height_ratios=[1, 2.5])
    ax_i = fig.add_subplot(gs[0, 0])
    ax_v = fig.add_subplot(gs[1, 0], sharex=ax_i)
    ax_z = fig.add_subplot(gs[:, 1])
    for k in keep:
        r, c = runs[k], colors[k]
        ts = (r['t'] - ZAP_ONSET) / 1e3
        ax_v.plot(ts, r['v'], color=c, lw=0.4)
        ax_z.plot(r['f'], r['z'], color=c, lw=1.6, label=labels[k])
        if is_resonant(r):                    # mark resonance peaks only
            ax_z.plot(r['peak_freq'], r['peak_impedance'], 'o', color=c,
                      ms=6)
    ax_i.plot(ts, ZAP_AMP * zap_current(r['t'], ZAP_F0, ZAP_F1, ZAP_DUR,
                                        ZAP_ONSET), color=INK, lw=0.4)
    ax_i.set_ylabel('I - Iapp (pA)')
    ax_i.tick_params(labelbottom=False)
    ax_i.set_title(f'{title}: ZAP {ZAP_F0:g}-{ZAP_F1:g} Hz, '
                   f'+-{ZAP_AMP:g} pA on constant Iapp', loc='left',
                   fontsize=10)
    ax_v.set(xlabel='time from chirp onset (s)', ylabel='V (mV)')
    ax_z.legend(title=legend_title, fontsize=7, title_fontsize=7,
                frameon=False, loc='best')
    ax_z.set(xscale='log', xlabel='frequency (Hz)', ylabel='|Z| (MOhm)',
             title='impedance (dot: resonance peak)')
    ax_z.title.set_fontsize(10)
    for ax in (ax_i, ax_v, ax_z):
        style(ax)
    fig.savefig(FIG_DIR / fname, dpi=200)
    plt.show()


def slug(name):
    return ''.join(ch if ch.isalnum() else '_' for ch in name).strip('_')


zap_results = {}
for name, params in ZAP_MODELS.items():
    runs = [run_zap(params, iapp) for iapp in ZAP_IAPP]
    zap_results[name] = runs
    print(f'\n{name}: ZAP {ZAP_F0:g}-{ZAP_F1:g} Hz, {ZAP_AMP:g} pA')
    print_zap(runs)
    colors = BLUE_RAMP[-len(runs):] if len(runs) <= len(BLUE_RAMP) \
        else [plt.cm.Blues(x) for x in np.linspace(0.35, 1, len(runs))]
    labels = [f'{r["iapp"]:g} ({r["iapp_pA"]:.0f} pA), {r["v_rest"]:.0f} mV'
              for r in runs]
    plot_zap(runs, name, f'zap_impedance_{slug(name)}.png', colors, labels,
             'Iapp uA/cm2, V')

# %% 4b. which current shapes the resonance? one current removed at a time
# Same ZAP on the same Iapp, with D, M, T or Na set to 0 (one at a time).
# Removing a current also moves the voltage (printed as V), so a change in
# |Z| mixes the missing current and the new voltage; runs that spike are
# listed but not plotted. KO_IAPP: one subthreshold Iapp per model, near
# threshold, where the full model resonates.
KO_IAPP = {'full model': 4., 'gm = 0, Pca = 20': 2.}   # uA/cm2
KNOCKOUTS = {'none': {}, 'no D': {'kd_golomb2007': 0.},
             'no M': {'km_mccarthy2023': 0.},
             'no T': {'cat_mccarthy2023': 0.},
             'no Na': {'nas_golomb2007': 0.}}

ko_results = {}
for name, params in ZAP_MODELS.items():
    iapp = KO_IAPP[name]
    runs = []
    for ko, gbar in KNOCKOUTS.items():
        if any(params['soma'][m] == 0 for m in gbar):
            continue                      # already absent in this model
        r = run_zap(with_gbar(params, **gbar), iapp)
        r['knockout'] = ko
        runs.append(r)
    ko_results[name] = runs
    print(f'\n{name}, Iapp = {iapp:g} uA/cm2, one current removed at a time')
    print_zap(runs, 'knockout', '{:>9}')
    colors = [INK if r['knockout'] == 'none' else
              CATEGORICAL[list(KNOCKOUTS).index(r['knockout']) - 1]
              for r in runs]
    labels = [f'{r["knockout"]}, {r["v_rest"]:.0f} mV' for r in runs]
    plot_zap(runs, f'{name}, Iapp = {iapp:g} uA/cm2',
             f'zap_knockouts_{slug(name)}_Iapp{iapp:g}.png', colors, labels,
             'removed, V')

# %% 5. comparison with experimental data (to do)
# Once the recordings are in, load them here and extract the same features
# from data and model, as in single_cell_sim/cells/interneuron.ipynb:
#   RMP, input resistance and membrane time constant (hyperpolarising step),
#   rheobase, f-I curve, first-spike latency, AP threshold, height, width,
#   AHP depth, and spike-frequency adaptation.
# Two things to set from the data before tuning conductances:
#   - the injected currents in nA (use density_to_nA in reverse, or switch
#     the protocols above to nA),
#   - the cell size: soma area and cm set the capacitance, so match the
#     measured capacitance or input resistance (_get_inh_soma uses
#     L = diam = 20 um).
