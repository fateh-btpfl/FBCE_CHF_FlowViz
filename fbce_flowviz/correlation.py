"""Power law for the interfacial wave speed with subcooled inlet, fitted to 31 runs.

    c = 0.00977 G^0.750 (1 + Ja)^-1.739        single-sided heating
    c = 1.353 times that                       double-sided heating

    c   interfacial wave speed, m/s
    G   mass velocity, kg/m2s
    Ja  Jakob number of the inlet subcooling, cp_f (T_sat - T_in) / h_fg

T_sat, the specific heat cp_f of saturated liquid and the latent heat h_fg are taken at the
inlet pressure (REFPROP 10.0, fluid C6F14, in the fit).
"""
import numpy as np

COEFFICIENT = 0.009769029204718333
EXPONENT_G = 0.7504041595889731
EXPONENT_JA = -1.7387394840504322
DOUBLE_SIDED_FACTOR = 1.3529659597155248

#: Range of the 31 runs. Outside it the law is an extrapolation.
RANGE = {"G": (200.0, 3200.0), "Ja": (0.040, 0.546)}


def jakob_number(cp_f, subcooling, h_fg):
    """Ja = cp_f * max(T_sat - T_in, 0) / h_fg, with cp_f in J/kgK, the subcooling in K, h_fg in J/kg."""
    return np.asarray(cp_f, float) * np.maximum(np.asarray(subcooling, float), 0.0) / np.asarray(h_fg, float)


def wave_speed(G, Ja, double_sided):
    """Interfacial wave speed in m/s for subcooled inlet. Accepts numbers or arrays."""
    c = COEFFICIENT * np.asarray(G, float) ** EXPONENT_G * (1.0 + np.asarray(Ja, float)) ** EXPONENT_JA
    return c * np.where(np.asarray(double_sided, bool), DOUBLE_SIDED_FACTOR, 1.0)


def in_range(G, Ja):
    """True where the mass velocity and the Jakob number lie inside the range of the fitted runs."""
    G, Ja = np.asarray(G, float), np.asarray(Ja, float)
    (g0, g1), (j0, j1) = RANGE["G"], RANGE["Ja"]
    return (G >= g0 * 0.999) & (G <= g1 * 1.001) & (Ja >= j0) & (Ja <= j1)
