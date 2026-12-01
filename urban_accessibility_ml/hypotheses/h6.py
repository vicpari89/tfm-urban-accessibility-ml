"""Rule of H6, fixed before looking at any importance. The explanation goes in notebook 0.17."""

TOP_K = 3  # dimensions in the top of each profile
REFUTED_MIN_COMMON = 2  # refuted if the three pairs share this many or more
NOT_REFUTED_MAX_COMMON = 1  # not refuted if the three pairs share this many or fewer
