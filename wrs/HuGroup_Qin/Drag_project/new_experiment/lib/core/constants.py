"""轻量常量：phase / score 名称、默认子目录名。"""

# Phase setting names (与 exp_plan 一致)
PHASE_SINGLE = "single"
PHASE_TWO = "two"
PHASE_FULL = "full"

# Trajectory-level EBM score types (实验二)
SCORE_MEAN = "S_mean"
SCORE_MAX = "S_max"
SCORE_BN = "S_bn"
SCORE_VIOL = "S_viol"
SCORE_OUT = "S_out"
SCORE_MIX = "S_mix"
SCORE_MARGIN = "S_margin"

ALL_SCORE_TYPES = (SCORE_MEAN, SCORE_MAX, SCORE_BN, SCORE_VIOL, SCORE_OUT, SCORE_MIX, SCORE_MARGIN)

# results/ 下子目录
SUBDIR_RAW = "raw"
SUBDIR_CACHE = "cache"
SUBDIR_FIGURES = "figures"
SUBDIR_SUMMARIES = "summaries"
SUBDIR_RUNS = "runs"

# 缓存文件前缀
CACHE_ENERGY = "energy_matrix"
CACHE_WINDOWS = "windows"
