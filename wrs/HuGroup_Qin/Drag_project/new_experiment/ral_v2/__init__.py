"""RAL v2 straight-line-first protocol (multi-object nested FPS grasps)."""

PROTOCOL_VERSION = "ral_v2"
PAIRED_PROTOCOL = "known_connected_paired_v1"
FLAT_CAMPAIGN = "paired_flat_v1"
GAMMA_E_PROPOSED = 32.0
MAIN_K = 20
GRASP_SUBSETS = ("G10", "G20", "G40")
CONNECTIVITY_SUBSETS = ("G10", "G20", "G40", "G80", "G120", "G160")
WITNESS_STRATA = ("c0", "cge1")
STRATUM_QUOTA = 35
PAIRED_REFINE_N = 70
PAIRED_REPAIR_N = 70
