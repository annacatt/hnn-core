COMMENT
Graded GABA-A synapse from a VIP interneuron, with the synaptic kinetics of
M. M. McCarthy's VIP model (VIPwithT.cpp, 2023, "i to i" synapse, y[5]):

  sgi(vpre) = 2 * (1 + tanh(vpre/4))          rise rate (/ms)
  ds/dt     = sgi(vpre) * (1 - s) - s / tau   tau = 10 ms
  i         = gmax * s * (v - e)              e = Ei = -80 mV

vpre is the presynaptic (VIP soma) voltage, read through a POINTER:
  syn = h.gabaa_vip_mccarthy2023(postsynaptic_segment)
  h.setpointer(vip_soma(0.5)._ref_v, 'vpre', syn)

What comes from the C++ and what does not:
- From the C++: the gating equation, tau (taui = 10 ms; the 5 ms declared at
  the top of Derive() is overwritten before use), e (Ei = -80 mV) and the
  initial value of s (0.0001).
- Not in the C++: the synaptic current itself. In VIPwithT.cpp s is computed
  but never enters any voltage equation, and no synaptic conductance exists.
  gmax is therefore a free parameter (uS, as for NEURON's Exp2Syn), and the
  target (an L5 pyramidal apical dendrite) is our choice.

No temperature dependence (as in the C++). One synapse per connection.
POINTERs work in serial simulations; parallel (MPI) runs would need
ParallelContext.source_var / target_var instead.

NEURON implementation: written for runscripts-rt (hnn-tuning format).
ENDCOMMENT

NEURON {
  POINT_PROCESS gabaa_vip_mccarthy2023
  POINTER vpre
  NONSPECIFIC_CURRENT i
  RANGE gmax, e, tau, s0, g, i
}

UNITS {
  (nA) = (nanoamp)
  (mV) = (millivolt)
  (uS) = (microsiemens)
}

PARAMETER {
  gmax = 0.001 (uS)   : free parameter (1 nS); not defined in the C++
  e = -80 (mV)        : Ei in VIPwithT.cpp
  tau = 10 (ms)       : taui in VIPwithT.cpp (decay)
  s0 = 0.0001 (1)     : sv[5] initial value in VIPwithT.cpp
}

ASSIGNED {
  v (mV)
  vpre (mV)
  i (nA)
  g (uS)
}

STATE {
  s (1)
}

INITIAL {
  s = s0
}

BREAKPOINT {
  SOLVE states METHOD cnexp
  g = gmax * s
  i = g * (v - e)
}

DERIVATIVE states {
  LOCAL sgi
  sgi = 2 * (1 + tanh(vpre / 4))   : /ms, vpre in mV (as in the C++)
  s' = sgi * (1 - s) - s / tau
}
