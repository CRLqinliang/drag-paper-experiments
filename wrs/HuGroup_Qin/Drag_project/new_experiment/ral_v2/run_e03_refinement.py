"""RAL-E03: matched feasible refinement with scalar soft and hard scores."""
from __future__ import annotations

from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.refinement_run import main

ensure_pythonpath()

if __name__ == "__main__":
    main()
