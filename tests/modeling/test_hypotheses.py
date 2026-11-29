import pandas as pd

from urban_accessibility_ml.modeling.hypotheses import MODELS, models_below, verdicts


def test_verdict_of_a_case_below_80_percent_in_two_models():
    summary = pd.DataFrame(
        [
            {
                "strategy": "mixed",
                "profile": "global",
                "feature_set": fs,
                "model": m,
                "f1_macro_mean": 1.0 if fs == "completo" else (0.5 if m in MODELS[:2] else 0.9),
            }
            for fs in ("completo", "calle")
            for m in MODELS
        ]
    )
    flags = models_below(summary, "calle")
    assert flags.iloc[0].tolist() == [True, True, False, False]
    assert verdicts(flags).tolist() == ["depende del modelo"]
    assert verdicts(flags.assign(**{m: False for m in MODELS})).tolist() == ["no refutada"]
    assert verdicts(flags.assign(**{m: True for m in MODELS})).tolist() == ["refutada"]
