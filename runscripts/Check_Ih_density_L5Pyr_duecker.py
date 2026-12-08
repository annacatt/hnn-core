# Check the density of the h-current (Ih) channels
# along the L5 pyramidal cell of the Duecker model.

import matplotlib.pyplot as plt
from neuron import h

from hnn_core.network_models import duecker_ET_model
from hnn_core.network_builder import load_custom_mechanisms

# 1) Load the NEURON channel files (.mod) used by hnn-core
load_custom_mechanisms()

# 2) Make the Duecker network and take the L5 pyramidal cell
net = duecker_ET_model()
cell = net.cell_types["L5_pyramidal"]["cell_object"]

# 3) Build this one cell in NEURON
cell.build()

# 4) Distances are measured from the soma
h.distance(0, 0.5, sec=cell._nrn_sections["soma"])


# Color of each part of the cell (same in both panels)
def get_color(sec_name):
    if sec_name == "soma":
        return "black"
    elif sec_name.startswith("basal") or sec_name == "apical_oblique":
        return "blue"
    else:
        return "red"


# 5) Make a figure with 2 panels side by side.
#    sharey=True -> both panels use the same vertical axis (height)
fig, (ax_morph, ax_ih) = plt.subplots(1, 2, sharey=True, figsize=(9, 7))

print("section          distance (um)   height (um)   gbar_Ih (S/cm2)")

for sec_name, sec in cell._nrn_sections.items():
    color = get_color(sec_name)

    # start and end point of this section: [x, y, z]
    start = cell.sections[sec_name].end_pts[0]
    end = cell.sections[sec_name].end_pts[-1]

    # LEFT panel: draw the section as a line (x horizontal, z vertical).
    # Line thickness is proportional to the section diameter
    # (exaggerated, otherwise it would be too thin to see).
    diam = cell.sections[sec_name].diam
    ax_morph.plot([start[0], end[0]], [start[2], end[2]],
                  color=color, linewidth=diam * 0.7, solid_capstyle="butt")

    # RIGHT panel: one dot per segment, placed at its height
    for seg in sec:
        dist = h.distance(seg)
        gbar = seg.gbar_Ih_hay2011
        # seg.x goes from 0 (start) to 1 (end) of the section
        height = start[2] + seg.x * (end[2] - start[2])

        print(f"{sec_name:15s}  {dist:12.1f}  {height:12.1f}   {gbar:.3e}")
        ax_ih.plot(gbar, height, "o", color=color)

# Labels
ax_morph.set_title("L5 pyramidal cell")
ax_morph.set_xlabel("x (um)")
ax_morph.set_ylabel("height (um)")
ax_morph.set_aspect("equal")

ax_ih.set_title("Ih density (gbar)\nred = apical, blue = basal/oblique, black = soma")
ax_ih.set_xlabel("gbar_Ih (S/cm2)")

plt.tight_layout()
plt.show()   # shown only, not saved
