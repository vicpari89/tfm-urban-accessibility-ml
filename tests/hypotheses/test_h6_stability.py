import pandas as pd

from urban_accessibility_ml.hypotheses.h6_stability import (
    fold_stability,
    save_stability,
    stability_summary,
)

DIMENSIONS_ORDER = [
    "pendiente", "anchura", "pavimento", "cruces", "senalizacion", "iluminacion", "mobiliario",
]  # fmt: skip


def long_table(profile: str, tops: dict[int, list[str]]) -> pd.DataFrame:
    """Importances 0.7, 0.6, 0.5 for the top of each fold, and 0 for the other 4 dimensions."""
    rows = [
        [profile, fold, d, [0.7, 0.6, 0.5][top.index(d)] if d in top else 0.0]
        for fold, top in tops.items()
        for d in DIMENSIONS_ORDER
    ]
    return pd.DataFrame(rows, columns=["perfil", "fold", "dimension", "media"])


TOPS = {
    0: ["anchura", "pavimento", "cruces"],
    1: ["anchura", "pavimento", "mobiliario"],
    2: ["pendiente", "cruces", "senalizacion"],
}


def test_fold_stability_counts_the_pairs_of_folds():
    result = fold_stability(long_table("funcional", TOPS), "media")
    assert result.values.tolist() == [
        [0, 1, 2, "anchura,pavimento"],
        [0, 2, 1, "cruces"],
        [1, 2, 0, ""],
    ]


def test_summary_of_the_pairs():
    pairs = pd.DataFrame(
        {
            "metodo": "gini",
            "perfil": "funcional",
            "en_comun": [2, 1, 0, 3],
        }
    )
    row = stability_summary(pairs).iloc[0]
    assert (row["minimo"], row["maximo"], row["parejas_con_2_o_mas"]) == (0, 3, 2)


def test_save_stability_writes_the_two_tables(tmp_path):
    table = pd.concat(
        [long_table(p, {0: TOPS[0], 1: TOPS[1]}) for p in ["funcional", "sensorial", "cognitiva"]]
    )
    tables = save_stability({"permutacion": table}, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "h6-estabilidad-folds.csv",
        "h6-estabilidad-resumen.csv",
    ]
    assert len(tables["h6-estabilidad-folds"]) == 3
    assert tables["h6-estabilidad-resumen"]["parejas_con_2_o_mas"].tolist() == [1, 1, 1]
