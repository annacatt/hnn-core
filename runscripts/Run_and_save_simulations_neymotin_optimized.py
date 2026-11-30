"""Re-run the Neymotin (Jones 2009) network with the parameters found by the
ERP + MUA + CSD optimization (CSD_optimization repo, session 2-gt030031027,
standards, Oscar job 9577944, Nov 24-25 2026), recording the transmembrane,
synaptic (isec), voltage and calcium data needed by the CSD decomposition scripts
(Understand_CSD_contributions_full_network_dataframe_neymotin.py,
Summary_CSD_neymotin.py).

Based on Run_and_save_simulations_neymotin.py. Differences:
  - the drives are the 6 optimized evoked drives (3 proximal, 3 distal), rebuilt
    from best_params.json exactly as in add_opt_drives() / set_params_opt_drives()
    of the optimization notebook (weights = 10 ** parameter, numspikes rounded,
    same synaptic delays, same order, default event_seed=2 / conn_seed=3);
  - the L2_basket -> L5_pyramidal distal GABAA weight is the optimized one;
  - tstop = 200 ms, like the optimization;
  - the cells are 30 um apart (INPLANE_DISTANCE), as in Run_and_save_simulations_neymotin.py.
    NOTE: run 9577944 was optimized with the default 1 um spacing (the probe was then
    beside a ~10 x 10 um network). The spacing does not change the spikes or the dipole
    (connection space constants scale with it), only LFP / CSD / electrode MUA.

Run it from the hnn-core root folder, like the other runscripts:
    python runscripts/Run_and_save_simulations_neymotin_optimized.py
"""
import json
import os
import pickle

import numpy as np

from hnn_core import JoblibBackend, jones_2009_model, simulate_dipole

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
RESULTS_DIR = os.path.expanduser(
    "~/Documents/Git_repos/CSD_optimization/results/"
    "erp_mua_csd_2-gt030031027_20261125_1501_job9623584"
)

#RESULTS_DIR = os.path.expanduser(
#    "~/Documents/Git_repos/CSD_optimization/results/"
#    "erp_mua_2-gt030031027_20261125_1501_job9623585"
#)


PARAMS_FILE = os.path.join(RESULTS_DIR, "best_params.json")
BEST_FIT_FILE = os.path.join(RESULTS_DIR, "best_fit_traces.npz")  # for the check at the end

# which simulation to run (same options as Run_and_save_simulations_neymotin.py):
#   "control"   : full network
#   "noinhib"   : no inhibition onto L5 pyramidal cells (L2/L5 basket -> L5_pyramidal set to 0)
#   "norecconn" : no recurrent connectivity at all (only the external drives are kept)
sim_variant = "control"

TSTOP = 200.0        # ms, as in the optimization
DT = 0.00625         # ms, as in the other decomposition runs (the optimization used 0.025)
N_TRIALS = 1         # trial 0 has the same drive spike times as the optimization
SCALING_FACTOR = 3000

# Cell spacing in um (10 x 10 grid -> 0-270 um, probe at x = y = 135 um in the middle).
# None = hnn-core default of 1 um, which is what run 9577944 used (wrong geometry for the CSD).
INPLANE_DISTANCE = 30.0

dt_tag = f"dt{str(DT).replace('.', '')}"
#out_file = (f"runscripts/data/sim_results_{dt_tag}_conn_dataframe_isec_v3_neymotin_"
#            f"optimized_2-gt030031027_inplane{INPLANE_DISTANCE or 1:g}_{sim_variant}.pkl")
# name of the optimization run, e.g. "erp_mua_2-gt030031027_20261125_1501_job9623585"
run_name = os.path.basename(os.path.normpath(RESULTS_DIR))
parts = run_name.split("_")
run_type = "_".join(parts[:-4])   # "erp_mua" or "erp_mua_csd"
session = parts[-4]               # "2-gt030031027"
job = parts[-1]                   # "job9623585"

# no suffix for the full network; "_noinhib" / "_norecconn" for the variants
variant_tag = "" if sim_variant == "control" else f"_{sim_variant}"

out_file = (f"runscripts/data/sim_results_{dt_tag}_conn_dataframe_isec_v3_neymotin_"
            f"optimized_{session}_{run_type}_{job}{variant_tag}.pkl")


# ----------------------------------------------------------------------------
# Network with the optimized drives
# ----------------------------------------------------------------------------
with open(PARAMS_FILE) as f:
    params = json.load(f)

net = jones_2009_model(use_dataframe=True)

# Same targets and synaptic delays as add_opt_drives() in the optimization notebook.
prox_cell_types = ["L5_pyramidal", "L5_basket", "L2_pyramidal", "L2_basket"]
dist_cell_types = ["L5_pyramidal", "L2_pyramidal", "L2_basket"]
prox_delays = {"L2_basket": 0.1, "L2_pyramidal": 0.1, "L5_basket": 1.0, "L5_pyramidal": 1.0}
dist_delays = {"L2_basket": 0.1, "L2_pyramidal": 0.1, "L5_pyramidal": 0.1}

# Order matters (it sets the drive gids, and so the drive spike times): all the
# proximal drives first, then the distal ones, as in the optimization.
drive_names = sorted(k[:-3] for k in params if k.endswith("_mu"))
drive_names = ([d for d in drive_names if d.startswith("evprox")]
               + [d for d in drive_names if d.startswith("evdist")])

for name in drive_names:
    location = "proximal" if name.startswith("evprox") else "distal"
    cell_types = prox_cell_types if location == "proximal" else dist_cell_types
    delays = prox_delays if location == "proximal" else dist_delays
    net.add_evoked_drive(
        name,
        mu=params[f"{name}_mu"],
        sigma=params[f"{name}_sigma"],
        numspikes=max(1, int(np.round(params.get(f"{name}_numspikes", 1)))),  # v2 runs: not optimized, always 1
        location=location,
        weights_ampa={ct: 10 ** params[f"{name}_{ct}_ampa"] for ct in cell_types},
        weights_nmda={ct: 10 ** params[f"{name}_{ct}_nmda"] for ct in cell_types},
        synaptic_delays=delays,
    )
    print(f"{name:8s} {location:8s} mu = {params[f'{name}_mu']:6.1f} ms, "
          f"sigma = {params[f'{name}_sigma']:5.1f} ms")

# Optimized recurrent connection: L2_basket -> L5_pyramidal, distal, GABAA
df = net.connectivity_df
mask = ((df["src_type"] == "L2_basket") & (df["target_type"] == "L5_pyramidal")
        & (df["receptor"] == "gabaa") & (df["template_loc"] == "distal"))
assert mask.sum() > 0, "L2_basket -> L5_pyramidal distal gabaa connection not found"
old_w = df.loc[mask, "weight"].unique()
net.connectivity_df.loc[mask, "weight"] = 10 ** params["L2i_L5e_distal_gabaa"]
print(f"L2_basket -> L5_pyramidal distal gabaa: weight {old_w} -> "
      f"{10 ** params['L2i_L5e_distal_gabaa']:.3g} ({int(mask.sum())} synapses)")

if INPLANE_DISTANCE is not None:
    net.set_cell_positions(inplane_distance=INPLANE_DISTANCE)

# Variants
if sim_variant == "norecconn":
    n_before = len(net.connectivity_df)
    net.clear_connectivity()  # keeps the drive connections, removes all cell-to-cell connections
    print(f"[norecconn] removed {n_before - len(net.connectivity_df)} recurrent synapses")
elif sim_variant == "noinhib":
    # weight 0 instead of deleting the rows, so the drive spike times stay the same
    mask = (net.connectivity_df["src_type"].isin(["L2_basket", "L5_basket"])
            & (net.connectivity_df["target_type"] == "L5_pyramidal"))
    net.connectivity_df.loc[mask, "weight"] = 0.0
    print(f"[noinhib] set weight = 0 on {int(mask.sum())} inhibitory synapses onto L5_pyramidal")
else:
    assert sim_variant == "control", f"unknown sim_variant {sim_variant!r}"

# Laminar probe: same as the optimization (27 contacts, 100 um apart, z = -550 to 2050)
depths = np.arange(-550, 2150, 100)
electrode_pos = [(135, 135, int(z)) for z in depths]
net.add_electrode_array("probe1", electrode_pos)

# transmembrane currents to record (new tm_currents interface, see Run_and_save_simulations_duecker.py).
# Same 10 channels as the old record_<channel>="all" options; mech/ref taken from hnn_core/mod/*.mod
record_method = "all" # or "soma"

tm_currents = {
    "agg_i_mem": {  # aggregated total transmembrane current
        "type": "derived",
        "mech": None,
        "ref": "_ref_i_membrane_",
        "per_segment": True,
        "recorded_sections": record_method,
    },
    "agg_i_cap": {  # aggregated capacitive current
        "type": "derived",
        "mech": None,
        "ref": "_ref_i_cap",
        "per_segment": True,
        "recorded_sections": record_method,
    },
    "ina_hh2": {  # Na (hh2)
        "type": "ionic",
        "mech": "hh2",
        "ref": "_ref_ina",
        "per_segment": True,
        "recorded_sections": record_method,
    },
    "ik_hh2": {  # K delayed rectifier (hh2)
        "type": "ionic",
        "mech": "hh2",
        "ref": "_ref_ik",
        "per_segment": True,
        "recorded_sections": record_method,
    },
    "il_hh2": {  # leak (hh2, NONSPECIFIC_CURRENT il)
        "type": "ionic",
        "mech": "hh2",
        "ref": "_ref_il",
        "per_segment": True,
        "recorded_sections": record_method,
    },
    "ik_kca": {  # Ca-activated K
        "type": "ionic",
        "mech": "kca",
        "ref": "_ref_ik",
        "per_segment": True,
        "recorded_sections": record_method,
    },
    "ik_km": {  # K, M-type
        "type": "ionic",
        "mech": "km",
        "ref": "_ref_ik",
        "per_segment": True,
        "recorded_sections": record_method,
    },
    "ica_ca": {  # Ca, high-threshold (USEION ca WRITE ica)
        "type": "ionic",
        "mech": "ca",
        "ref": "_ref_ica",
        "per_segment": True,
        "recorded_sections": record_method,
    },
    "ica_cat": {  # Ca, T-type: cat.mod writes NONSPECIFIC_CURRENT i, not ica
        "type": "ionic",
        "mech": "cat",
        "ref": "_ref_i",
        "per_segment": True,
        "recorded_sections": record_method,
    },
    "i_ar": {  # h-current / anomalous rectifier (NONSPECIFIC_CURRENT i)
        "type": "ionic",
        "mech": "ar",
        "ref": "_ref_i",
        "per_segment": True,
        "recorded_sections": record_method,
    },
}


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
with JoblibBackend(1):
    dpls = simulate_dipole(
        net,
        tstop=TSTOP,
        dt=DT,
        n_trials=N_TRIALS,
        tm_currents=tm_currents,
        record_isec="all",   # synaptic currents
        record_vsec="all",   # voltages
        record_ca="all",     # calcium concentration
    )

# Check: compare with the optimization's best fit (trial 0, dt = 0.025 there).
# Both smoothed as in the optimization (window from the run's settings.json) before the correlation.
try:
    with open(os.path.join(RESULTS_DIR, "settings.json")) as f:
        smooth_ms = json.load(f)["window_length"]
    ref = np.load(BEST_FIT_FILE)
    sim_dpl = dpls[0].copy().smooth(smooth_ms)
    # trial 0 of the best fit = the trial the optimizer scored (not the 10-trial average)
    from hnn_core.dipole import Dipole
    ref_dpl = Dipole(ref["times"], ref["dipole_trials"][0]).smooth(smooth_ms)
    ref_on_sim = np.interp(sim_dpl.times, ref_dpl.times, ref_dpl.data["agg"])
    r = np.corrcoef(sim_dpl.data["agg"], ref_on_sim)[0, 1]
    print(f"Check: r(new dipole, optimization best fit) = {r:.3f} "
          "(close to 1 means the network was rebuilt correctly)")
except Exception as err:  # the check must not stop the saving
    print("Check against best_fit_traces.npz skipped:", err)

l5_component_channels = [
    "agg_i_cap",
    "ina_hh2",
    "ik_hh2",
    "ik_kca",
    "ik_km",
    "ica_ca",
    "ica_cat",
    "il_hh2",
    "i_ar",
]


for dpl in dpls:
    dpl.scale(SCALING_FACTOR)

dpl = dpls[0]
times = net.cell_response.times


def _to_numpy_nested(d):
    """Recursively convert every leaf list in a nested dict to a numpy array, in place."""
    for key, value in d.items():
        if isinstance(value, dict):
            _to_numpy_nested(value)
        else:
            d[key] = np.asarray(value, dtype=float)


def convert_currents_to_numpy(net, channels=None, include_isec=True,
                               include_vsec=True, include_ca=True):
    cr = net.cell_response
    cr._times = np.asarray(cr.times, dtype=float)

    channels = channels or list(cr.tm_currents.keys())
    for channel in channels:
        for trial_data in cr.tm_currents[channel]["data"]:
            _to_numpy_nested(trial_data)

    for flag, attr in [(include_isec, "_isec"), (include_vsec, "_vsec"), (include_ca, "_ca")]:
        if flag:
            for trial_data in getattr(cr, attr):
                _to_numpy_nested(trial_data)

convert_currents_to_numpy(net, include_isec=True)

results = {
    "net": net,
    "dpl": dpl,
    "dt": net._dt,
    "scaling_factor": SCALING_FACTOR,
    "depths": depths,
    "times": times,
    "sim_variant": sim_variant,
    "optimized_params": params,
    "params_file": PARAMS_FILE,
    "inplane_distance": INPLANE_DISTANCE,
}
os.makedirs(os.path.dirname(out_file), exist_ok=True)
print("Saving", out_file)
with open(out_file, "wb") as f:
    pickle.dump(results, f)
