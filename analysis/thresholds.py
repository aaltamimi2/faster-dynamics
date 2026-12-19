"""Locked thresholds, equivalence margins, and gate selectors (GROMACS-validation.md v1.0).

Frozen prior to unblinding candidate results. NEVER relax post hoc; any change
requires a versioned amendment in validation/plan/freeze_manifest.json.
"""
from __future__ import annotations

from dataclasses import dataclass

# Section 11: G2 forces, energies, kinetic/controls, virial, pressure (against matching stock)
G2_FORCE_REL_L2_MAX = 5e-5
G2_FORCE_ATOM_RMS_MAX = 5e-4  # kJ mol^-1 nm^-1
G2_FORCE_ATOM_MAX_FLOOR = 0.005
G2_FORCE_ATOM_MAX_REL = 1e-3
G2_FORCE_COMP_ABS = 0.01
G2_FORCE_COMP_REL = 2e-4

G2_ENERGY_ABS = 0.005  # kJ/mol
G2_ENERGY_REL = 2e-5
G2_COULOMB_ZERO_Q_MAX = 1e-5

G2_TEMP_REL_MAX = 1e-5
G2_BOX_NM_MAX = 1e-6
G2_LAMBDA_MAX = 1e-6
G2_CONSTR_RMSD_MAX = 1e-5

G2_VIRIAL_REL_FROB_MAX = 1e-4
G2_VIRIAL_ASYM_REL_MAX = 2e-5
G2_VIRIAL_COMP_ABS = 0.1
G2_VIRIAL_COMP_REL = 5e-5

G2_PRESSURE_ABS = 0.05  # bar
G2_PRESSURE_REL = 5e-5
G2_SURF_TENS_ABS = 1.0
G2_SURF_TENS_REL = 1e-4

# Section 11: Option A independent CPU-double diagnostic on System A
OPTION_A_SCALAR_MULT = 3.0
OPTION_A_VIRIAL_FLOOR = 0.05
OPTION_A_ENERGY_FLOOR = 0.002
OPTION_A_VIRIAL_RMS_MULT = 2.5
OPTION_A_TRAJ_STEPS = (1, 2, 5, 10, 25)
OPTION_A_TRAJ_MULT = 3.0
OPTION_A_DESCRIPTIVE_STEPS = (100,)

# Section 16: C03 FP64 converged-Ewald charged-site limits
C03_CHARGED_REL_L2_MAX = 1e-4
C03_CHARGED_RMS_MAX = 0.002
C03_CHARGED_PEAK_MAX = 0.01
C03_CHARGED_VS_MESH_FRAC = 0.05
C03_ENERGY_ABS = 0.005
C03_ENERGY_REL = 2e-5
C03_ENERGY_VS_MESH_FRAC = 0.05

# Section 13: G4 ensemble design & ESS/stationarity prerequisites
G4_CONFIRMATORY_N = 6
G4_CI_ALPHA_EQUIV = 0.10  # two-sided 90% CI -> TOST at alpha=0.05
G4_CI_ALPHA_EST = 0.05  # two-sided 95% estimation CI
G4_MIN_ESS_PER_TRACE = 20.0
G4_CORE_DISCARD_NS = 20.0
G4_TRANSFER_DISCARD_NS = 10.0

# Section 15: WAT TIP3P reference
WAT_IAPWS_DENSITY_300K = 997.0  # kg/m^3 at 0.1 MPa, 300 K
WAT_NPT_DISCARD_NS = 1.0
WAT_NVE_REF_PS = 20.0
WAT_DOF_NOMINAL = 60000
WAT_TEMP_K = 300.0
WAT_NVE_FUTURE_NATIVE_MARGIN = 1e-5  # ns^-1 (section 27, future native AA only)

# Section 18: Paired timing & qualification
SPEED_BLOCKS_REQUIRED = 6
SPEED_MIN_MEASURED_S = 30.0
SPEED_MIN_RESET_STEP = 5000
SPEED_RATE_CROSSCHECK_REL = 0.005  # 0.5%
SPEED_QUALIFIED_LOWER_CI = 1.05
SPEED_5X_LOWER_CI = 5.0
T_CRIT_95_DF5 = 2.5705818356  # matches figure-kit/add_results.py
T_CRIT_90_DF5 = 2.0150483727  # two-sided 90% t interval, df=5


@dataclass(frozen=True)
class EquivalenceEndpoint:
    key: str
    systems: tuple[str, ...]  # ("ALL",) or subset
    kind: str  # "diff" (P - S) or "ratio" (log(P/S) back-transformed)
    low: float
    high: float
    units: str
    primary: bool
    description: str


G4_ENDPOINTS: tuple[EquivalenceEndpoint, ...] = (
    # All primary CG systems (A, B, W32768, M, Y)
    EquivalenceEndpoint("temp_total", ("ALL",), "diff", -0.10, 0.10, "K", True, "Total temperature"),
    EquivalenceEndpoint("temp_group_0", ("A",), "diff", -0.10, 0.10, "K", True, "Coupled group SC_LIPID temperature"),
    EquivalenceEndpoint("temp_group_1", ("A",), "diff", -0.10, 0.10, "K", True, "Coupled group W temperature"),
    EquivalenceEndpoint("density", ("ALL",), "ratio", 0.995, 1.005, "ratio", True, "Instantaneous mass density ratio"),
    EquivalenceEndpoint("volume", ("ALL",), "ratio", 0.995, 1.005, "ratio", True, "Instantaneous box volume ratio"),
    EquivalenceEndpoint("u_per_bead", ("ALL",), "diff", -0.02, 0.02, "kJ mol^-1 bead^-1", True, "Potential energy per bead"),
    EquivalenceEndpoint("k_per_bead", ("ALL",), "diff", -0.02, 0.02, "kJ mol^-1 bead^-1", True, "Kinetic energy per bead"),
    EquivalenceEndpoint("lj_sr_per_bead", ("ALL",), "diff", -0.02, 0.02, "kJ mol^-1 bead^-1", True, "LJ-SR energy per bead"),
    EquivalenceEndpoint("pressure_hydro", ("ALL",), "diff", -2.0, 2.0, "bar", True, "Mean hydrostatic pressure trace(P)/3"),
    EquivalenceEndpoint("conserved_drift", ("ALL",), "diff", -0.10, 0.10, "kJ mol^-1 bead^-1 ns^-1", True, "Conserved energy drift (mean increment)"),
    # System A specific
    EquivalenceEndpoint("pressure_aniso", ("A",), "diff", -5.0, 5.0, "bar", True, "Pzz - (Pxx + Pyy)/2"),
    EquivalenceEndpoint("apl", ("A",), "ratio", 0.99, 1.01, "ratio", True, "Area per lipid Lx*Ly/144"),
    EquivalenceEndpoint("d_hh", ("A",), "diff", -0.05, 0.05, "nm", True, "Bilayer head-to-head thickness"),
    EquivalenceEndpoint("s_cg", ("A",), "diff", -0.02, 0.02, "order", True, "Tail bond CG order parameter"),
    EquivalenceEndpoint("improper_mean", ("A",), "diff", -1.0, 1.0, "kJ/mol", True, "CHOL improper mean per box"),
    EquivalenceEndpoint("apl_sd", ("A",), "ratio", 0.85, 1.15, "ratio", True, "APL standard deviation ratio"),
    EquivalenceEndpoint("box_lz", ("A",), "ratio", 0.995, 1.005, "ratio", True, "Box Lz ratio"),
    # B and Y local structure
    EquivalenceEndpoint("tail_rdf_peak", ("B", "Y"), "diff", -0.04, 0.04, "nm", True, "Intermolecular tail RDF peak position"),
    EquivalenceEndpoint("tail_coord_1", ("B", "Y"), "ratio", 0.95, 1.05, "ratio", True, "First-shell tail coordination ratio"),
    # W32768 and M local structure
    EquivalenceEndpoint("ww_rdf_peak", ("W32768", "M"), "diff", -0.02, 0.02, "nm", True, "W-W RDF peak position"),
    EquivalenceEndpoint("ww_coord_1", ("W32768", "M"), "ratio", 0.97, 1.03, "ratio", True, "W-W first-shell coordination ratio"),
    EquivalenceEndpoint("m_bond_mean", ("M",), "diff", -0.005, 0.005, "nm", True, "DMSO SC6-TP6 bond mean length"),
    # Separate micelle assembly claim (non-primary intersection)
    EquivalenceEndpoint("micelle_mean_size", ("B", "Y"), "ratio", 0.90, 1.10, "ratio", False, "Weight-avg cluster size sum(n^2)/sum(n)"),
    EquivalenceEndpoint("micelle_monomer_frac", ("B", "Y"), "diff", -0.03, 0.03, "fraction", False, "Monomer fraction"),
)

G4_ENDPOINT_MAP: dict[str, EquivalenceEndpoint] = {e.key: e for e in G4_ENDPOINTS}


def primary_endpoints_for_system(system: str) -> list[EquivalenceEndpoint]:
    return [e for e in G4_ENDPOINTS if e.primary and ("ALL" in e.systems or system in e.systems)]


VALID_TERMINAL_STATUSES: frozenset[str] = frozenset({
    "PLANNED", "BLOCKED", "UNSUPPORTED", "OOM", "INVALID", "FAIL", "INCONCLUSIVE", "PASS", "CONTEXT", "VALID", "SCREEN",
})
