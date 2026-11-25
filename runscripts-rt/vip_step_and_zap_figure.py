"""Two figures of the VIP cell, for two models side by side:

    left column:  full model
    right column: reduced model (no M-current, Pca = 20, D-current kept)

With ADD_H = True (settings below), two more columns: the same two models
with an h-current (Ih_hay2011), and an extra 'h' current panel in figure 1.

Figure 1 (vip_step_currents.png): response to a depolarizing current
    row 1: voltage when a constant depolarizing current is turned on
    rows 2-7: the ionic currents during that run: Na, Kdr, D, M, T and leak
        (uA/cm2, NEURON sign convention: positive = outward, negative =
        inward; each panel has its own y scale)

Figure 2 (vip_zap_impedance_<ZAP_TYPE>.png): ZAP trials and impedance
    row 1: the ZAP current (ZAP_TYPE: Lee-Dalley chirp 0.5 -> 40 Hz in 20 s,
        or Michelle's C++ ZAP ~360 -> 0.1 Hz in 5 s), added on top of a
        constant current Iapp
    row 2: voltage of each trial, one color per Iapp
    row 3: impedance |Z| against frequency, dot = resonance peak
    Trials where the cell spikes are not plotted (they are printed).

Run from the runscripts-rt folder (or with the VS Code run button):
    python vip_step_and_zap_figure.py

It takes a few minutes (each ZAP run is ~23 s of simulated time).
The model and helper functions come from vip_cell.py.
"""

import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from neuron import h

from vip_cell import (CELSIUS, DT, V_INIT, delete_cell, density_to_nA,
                      get_vip_cell, run_waveform_clamp, spike_times,
                      vip_params, zap_current)


# ---------------- settings you can change ----------------

# depolarizing current (figure 1)
# one value per model: [full model, reduced model], in uA/cm2
# (C++ runs: 9.8 for the full model, 5 for gm = 0, Pca = 20)
STEP_IAPPS = [9.8, 5.]
STEP_DELAY = 500.      # ms before the current is turned on
STEP_TSTOP = 5000.     # ms, total length of the run

# ZAP (figure 2)
ZAP_IAPPS = [0., 2., 3., 4., 5.]   # uA/cm2, constant currents under the ZAP
ZAP_AMP = 5.           # pA, amplitude of the ZAP (used for both ZAP types)

# which ZAP to use:
#   'lee_dalley': the chirp of the Lee, Dalley et al. 2023 recordings,
#                 frequency RISES from ZAP_F0 to ZAP_F1 in ZAP_DUR
#   'mccarthy':   the ZAP in Michelle's VIPwithT.cpp (switched off there),
#                 frequency FALLS from ~360 Hz to 0.1 Hz in 5 s.
#                 Her amplitude is 0.002 uA/cm2 = ~0.025 pA in this cell;
#                 set ZAP_AMP = 0.025 to use exactly that.
ZAP_TYPE = 'mccarthy'

ZAP_F0 = 0.5           # Hz, start frequency (lee_dalley)
ZAP_F1 = 40.           # Hz, end frequency (lee_dalley)
ZAP_DUR = 20000.       # ms, length of the ZAP (lee_dalley)
# |Z| is shown from ZAP_F0 to ZAP_F1 for both types, so they compare
SETTLE = 3000.         # ms at the constant current before recording
PAD = 500.             # ms recorded before and after the ZAP

# h-current (Ih_hay2011 from hnn_core/mod, reversal -45 mV)
# ADD_H = True adds two more models (columns): the full and the reduced model
# with an h-current of conductance H_GBAR. The first two columns stay without h.
ADD_H = True
H_GBAR = 5e-3          # S/cm2 (= 0.05 mS/cm2); a first guess, not fitted

# figures are saved next to this script, in figures/
FIG_DIR = Path(__file__).parent / 'figures'

# ---------------- the two models ----------------

# full model: the parameters in vip_cell.py
full_params = copy.deepcopy(vip_params)

# reduced model: no M-current, T-current with Pca = 20 instead of 80
reduced_params = copy.deepcopy(vip_params)
reduced_params['soma']['km_mccarthy2023'] = 0.
reduced_params['soma']['cat_mccarthy2023'] = 20 * 0.00029e-3

models = [full_params, reduced_params]
model_names = ['full model', 'reduced: D only, Pca = 20']
step_iapps = [STEP_IAPPS[0], STEP_IAPPS[1]]

# optional: the same two models with an h-current
if ADD_H:
    # the models without h get the h mechanism with gbar = 0, so every
    # model has the same current panels (h is a flat line at 0 there)
    full_params['soma']['Ih_hay2011'] = 0.
    reduced_params['soma']['Ih_hay2011'] = 0.

    full_h_params = copy.deepcopy(full_params)
    full_h_params['soma']['Ih_hay2011'] = H_GBAR

    reduced_h_params = copy.deepcopy(reduced_params)
    reduced_h_params['soma']['Ih_hay2011'] = H_GBAR

    models = models + [full_h_params, reduced_h_params]
    model_names = model_names + [f'full model + h ({H_GBAR:g} S/cm2)',
                                 f'reduced + h ({H_GBAR:g} S/cm2)']
    step_iapps = step_iapps + [STEP_IAPPS[0], STEP_IAPPS[1]]

n_models = len(models)    # number of columns in the figures

# ---------------- the ionic currents to record ----------------
# name shown on the plot, and the NEURON variable (current of that mechanism)
current_names = ['Na', 'Kdr', 'D', 'M', 'T', 'leak']
current_vars = ['ina_nas_golomb2007', 'ik_kdr_golomb2007',
                'ik_kd_golomb2007', 'ik_km_mccarthy2023',
                'i_cat_mccarthy2023', 'i_pas']
current_colors = ['tab:red', 'tab:blue', 'tab:green', 'tab:purple',
                  'tab:orange', 'tab:gray']
if ADD_H:
    current_names.append('h')
    current_vars.append('ihcn_Ih_hay2011')
    current_colors.append('tab:brown')


# ======================================================================
# Figure 1: step current, voltage and ionic currents
# ======================================================================

n_rows = 1 + len(current_names)     # voltage, then one row per current
fig1, axes1 = plt.subplots(n_rows, n_models, figsize=(6 * n_models, 12),
                           height_ratios=[2] + [1] * len(current_names),
                           constrained_layout=True)

for col in range(n_models):
    params = models[col]
    name = model_names[col]
    step_iapp = step_iapps[col]
    print('\n' + name)

    # build the cell and add the step current
    cell = get_vip_cell(params)
    soma = cell._nrn_sections['soma']
    amp = density_to_nA(soma, step_iapp)

    stim = h.IClamp(soma(0.5))
    stim.delay = STEP_DELAY
    stim.dur = 1e9
    stim.amp = amp

    # record time, voltage and each ionic current
    t_vec = h.Vector().record(h._ref_t)
    v_vec = h.Vector().record(soma(0.5)._ref_v)
    i_vecs = []
    for var in current_vars:
        ref = getattr(soma(0.5), '_ref_' + var)
        i_vecs.append(h.Vector().record(ref))

    # run
    h.dt = DT
    h.celsius = CELSIUS
    h.finitialize(V_INIT)
    h.continuerun(STEP_TSTOP)

    t = t_vec.as_numpy().copy()
    v = v_vec.as_numpy().copy()
    currents = []
    for vec in i_vecs:
        currents.append(vec.as_numpy().copy() * 1000)   # mA/cm2 -> uA/cm2
    stim = None
    delete_cell()

    n_spikes = len(spike_times(t, v))
    print(f'  step Iapp = {step_iapp} uA/cm2 ({amp * 1000:.0f} pA): '
          f'{n_spikes} spikes')

    # row 1: voltage
    ax = axes1[0, col]
    ax.plot(t / 1000, v, 'k', lw=0.5)
    ax.axvline(STEP_DELAY / 1000, color='gray', ls='--', lw=0.8)
    ax.set_title(f'{name}\nIapp = {step_iapp} uA/cm2 from '
                 f'{STEP_DELAY / 1000:g} s')
    ax.set_ylabel('V (mV)')
    ax.set_xlim(0, STEP_TSTOP / 1000)

    # rows 2-7: one ionic current per row
    for k in range(len(current_names)):
        ax = axes1[1 + k, col]
        ax.plot(t / 1000, currents[k], color=current_colors[k], lw=0.5)
        ax.axhline(0, color='gray', lw=0.5)
        ax.set_ylabel(f'{current_names[k]}\n(uA/cm2)')
        ax.set_xlim(0, STEP_TSTOP / 1000)
    axes1[n_rows - 1, col].set_xlabel('time (s)')

fig1_file = FIG_DIR / 'vip_step_currents.png'
fig1.savefig(fig1_file, dpi=200)
print('\nsaved', fig1_file)


# ======================================================================
# Figure 2: ZAP trials and impedance
#   row 1: the ZAP current
#   row 2: voltage of each subthreshold trial (one color per Iapp)
#   row 3: impedance |Z| against frequency (dot: resonance peak)
# Trials where the cell spikes are not plotted (they are printed).
# ======================================================================

# time axis and ZAP shape (same for every trial)
dt_rec = 0.1                                   # ms, recording step
zap_onset = SETTLE + PAD                       # ms


def mccarthy_zap(t, onset):
    """Michelle's ZAP from VIPwithT.cpp, amplitude 1 (t in ms):
        sin(2 pi Fbeg (END - t) (Fend/Fbeg)**((END - t)/END))
    with Fbeg = 0.0001 and Fend = 0.05 (per ms) and END = 5000 ms.
    t is counted from the ZAP onset; zero outside the 5 s."""
    Fbeg = 0.0001
    Fend = 0.05
    END = 5000.
    time = t - onset
    shape = np.sin(2 * np.pi * Fbeg * (END - time)
                   * (Fend / Fbeg) ** ((END - time) / END))
    during = (time >= 0) & (time < END)
    return np.where(during, shape, 0.)


if ZAP_TYPE == 'mccarthy':
    zap_dur = 5000.                            # ms
    zap_label = 'McCarthy ZAP, ~360 -> 0.1 Hz in 5 s'
    t_stim = np.arange(0, zap_onset + zap_dur + PAD, dt_rec)
    zap_shape = mccarthy_zap(t_stim, zap_onset)
else:
    zap_dur = ZAP_DUR
    zap_label = f'Lee-Dalley ZAP, {ZAP_F0:g} -> {ZAP_F1:g} Hz in ' \
                f'{ZAP_DUR / 1000:g} s'
    t_stim = np.arange(0, zap_onset + zap_dur + PAD, dt_rec)
    zap_shape = zap_current(t_stim, ZAP_F0, ZAP_F1, zap_dur, zap_onset)
print('\nZAP:', zap_label)

# one color per Iapp (light to dark blue)
colors = plt.cm.Blues(np.linspace(0.4, 1.0, len(ZAP_IAPPS)))

# impedance settings (same as vip_single_cell.py)
N_BINS = 40        # |Z| is averaged in this many log-spaced frequency bins
LOW_F = 1.0        # Hz, |Z| below this is the "low-frequency impedance"
RES_RATIO = 1.05   # resonance if peak |Z| > 1.05 x low-frequency |Z|


def impedance(t, v, i):
    """|Z| (MOhm) against frequency (Hz) during the ZAP.
    t in ms, v in mV, i in nA. Same method as vip_single_cell.py."""
    # only the part of the run where the ZAP is on
    during = (t >= zap_onset) & (t < zap_onset + zap_dur)
    dv = v[during] - v[during].mean()
    di = i[during] - i[during].mean()

    # Fourier transform: Z = V(f) / I(f), in mV/nA = MOhm
    f = np.fft.rfftfreq(len(dv), dt_rec / 1000)
    z = np.abs(np.fft.rfft(dv) / np.fft.rfft(di))

    # keep the ZAP frequency range
    band = (f >= ZAP_F0) & (f <= ZAP_F1)
    f = f[band]
    z = z[band]

    # average in log-spaced bins to smooth the curve
    edges = np.geomspace(ZAP_F0, ZAP_F1, N_BINS + 1)
    f_bins = []
    z_bins = []
    for b in range(N_BINS):
        in_bin = (f >= edges[b]) & (f < edges[b + 1])
        if in_bin.any():
            f_bins.append(np.exp(np.log(f[in_bin]).mean()))
            z_bins.append(z[in_bin].mean())
    return np.array(f_bins), np.array(z_bins)


fig2, axes2 = plt.subplots(3, n_models, figsize=(6 * n_models, 10),
                           height_ratios=[1, 2.5, 2.5],
                           constrained_layout=True)

for col in range(n_models):
    params = models[col]
    name = model_names[col]
    print('\n' + name)

    # row 1: the ZAP current itself
    keep = t_stim >= SETTLE
    ax = axes2[0, col]
    ax.plot((t_stim[keep] - zap_onset) / 1000, ZAP_AMP * zap_shape[keep],
            'k', lw=0.4)
    ax.set_title(f'{name}\n{zap_label}, '
                 f'+-{ZAP_AMP:g} pA on top of Iapp')
    ax.set_ylabel('ZAP (pA)')
    ax.set_xlabel('time from ZAP onset (s)')

    ax_v = axes2[1, col]
    ax_z = axes2[2, col]

    for k in range(len(ZAP_IAPPS)):
        iapp = ZAP_IAPPS[k]
        cell = get_vip_cell(params)
        soma = cell._nrn_sections['soma']
        iapp_nA = density_to_nA(soma, iapp)
        current = iapp_nA + ZAP_AMP / 1000 * zap_shape    # nA
        t, v, i = run_waveform_clamp(cell, t_stim, current,
                                     record_dt=dt_rec)
        delete_cell()

        # spikes after settling?
        keep = t >= SETTLE
        n_spikes = len(spike_times(t[keep], v[keep]))
        if n_spikes > 0:
            print(f'  Iapp = {iapp:g}: {n_spikes} spikes, not plotted')
            continue

        # impedance and resonance
        f, z = impedance(t, v, i)
        z_low = z[f <= LOW_F].mean()
        k_peak = np.argmax(z)
        f_peak = f[k_peak]
        z_peak = z[k_peak]
        ratio = z_peak / z_low
        resonant = ratio > RES_RATIO and f_peak > LOW_F
        v_mean = v[keep].mean()

        if resonant:
            print(f'  Iapp = {iapp:g}: V {v_mean:.1f} mV, |Z| low '
                  f'{z_low:.0f} MOhm, resonance at {f_peak:.1f} Hz '
                  f'(peak ratio {ratio:.2f})')
        else:
            print(f'  Iapp = {iapp:g}: V {v_mean:.1f} mV, |Z| low '
                  f'{z_low:.0f} MOhm, no resonance')

        # row 2: voltage
        label = f'{iapp:g} ({iapp_nA * 1000:.0f} pA), {v_mean:.0f} mV'
        ax_v.plot((t[keep] - zap_onset) / 1000, v[keep], color=colors[k],
                  lw=0.4)

        # row 3: impedance
        ax_z.plot(f, z, color=colors[k], lw=1.6, label=label)
        if resonant:
            ax_z.plot(f_peak, z_peak, 'o', color=colors[k], ms=6)
            # write the resonance frequency just above the dot
            ax_z.annotate(f'{f_peak:.1f} Hz', (f_peak, z_peak),
                          textcoords='offset points', xytext=(0, 7),
                          ha='center', fontsize=8, color=colors[k])

    ax_v.set_xlabel('time from ZAP onset (s)')
    ax_v.set_ylabel('V (mV)')
    ax_z.set_xscale('log')
    ax_z.set_xlabel('frequency (Hz)')
    ax_z.set_ylabel('|Z| (MOhm)')
    ax_z.set_title('impedance (dot: resonance peak)', fontsize=10)
    ax_z.legend(title='Iapp uA/cm2, V', fontsize=7, title_fontsize=7)

fig2_file = FIG_DIR / f'vip_zap_impedance_{ZAP_TYPE}.png'
fig2.savefig(fig2_file, dpi=200)
print('\nsaved', fig2_file)

plt.show()
