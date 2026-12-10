import pandas as pd
import pytest

from urban_accessibility_ml.config import PROFILES, REPORTS_DIR
from urban_accessibility_ml.hypotheses.refutation import MODELS, STRATEGIES
from urban_accessibility_ml.modeling.noise import LEVELS, NOISY_FEATURE_SETS

KEY = ["estrategia", "conjunto", "perfil", "modelo", "nivel"]


@pytest.fixture(scope="module")
def noise():
    return pd.read_csv(REPORTS_DIR / "results" / "ruido.csv")


def test_has_a_row_per_strategy_feature_set_profile_model_and_level(noise):
    # 3 strategies x 2 feature sets x 4 profiles x 4 models x 3 levels
    assert len(noise) == 3 * 2 * 4 * 4 * 3
    assert not noise.duplicated(KEY).any()
    assert set(noise["estrategia"]) == set(STRATEGIES)
    assert set(noise["conjunto"]) == set(NOISY_FEATURE_SETS)
    assert set(noise["perfil"]) == set(PROFILES)
    assert set(noise["modelo"]) == set(MODELS)
    assert sorted(noise["nivel"].unique()) == LEVELS


def test_has_no_empty_values(noise):
    assert not noise.isna().any().any()


def test_f1_without_noise_is_the_one_of_the_tuned_matrix(noise):
    matrix = pd.read_csv(REPORTS_DIR / "results" / "experiment-matrix-tuned.csv")
    mean = matrix.groupby(["strategy", "feature_set", "profile", "model"])["f1_macro"].mean()
    expected = mean.rename_axis(["estrategia", "conjunto", "perfil", "modelo"]).rename("matriz")
    joined = noise.join(expected, on=["estrategia", "conjunto", "perfil", "modelo"])
    assert joined["matriz"].notna().all()
    assert (joined["f1_sin_ruido"] - joined["matriz"]).abs().max() < 1e-9
