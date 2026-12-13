import pytest
import pandas as pd

from urban_accessibility_ml.hypotheses.h7 import h7_ratios, h7_ratios_by_profile, h7_summary, save_h7, slope_matrix


def _write(folder, file, variant, f1s):
    rows = [
        {"variante": variant, "profile": "global", "model": "m", "fold": i, "f1_macro": f}
        for i, f in enumerate(f1s)
    ]
    path = folder / file
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame(rows)]).to_csv(path, index=False)


def _folder(tmp_path):
    _write(tmp_path, "0.21-h7-f1.csv", "inventario", [0.9, 1.0])
    _write(tmp_path, "0.21-h7-f1.csv", "mdt02", [0.8, 0.9])
    _write(tmp_path, "0.21-h7-sin-pendiente-f1.csv", "sin_pendiente", [0.85, 0.85])
    for v, f in [("cartografico_aereo", 0.8), ("mas_pendiente_inventario", 0.9), ("mas_pendiente_mdt02", 0.7)]:
        _write(tmp_path, "0.21-h7-cartografico-f1.csv", v, [f, f])
    _write(tmp_path, "0.22-h7-pendiente-total-f1.csv", "mas_pendiente_total", [0.8, 0.8])
    return tmp_path


def test_ratio_is_mdt02_over_inventory(tmp_path):
    folder = _folder(tmp_path)
    assert h7_ratios("completo", folder)["cociente"].iloc[0] == pytest.approx(0.85 / 0.95)


def test_summary_counts_cases_against_the_set_without_slope(tmp_path):
    summary = h7_summary("cartografico_aereo", _folder(tmp_path)).set_index("variante")
    assert summary.loc["original", "casos_mejoran"] == 1
    assert summary.loc["MDT02", "casos_empeoran"] == 1
    assert summary.loc["MDT02 total", "cambio_medio"] == 0


def test_save_writes_both_files(tmp_path):
    save_h7(_folder(tmp_path))
    assert (tmp_path / "h7-cocientes.csv").exists() and (tmp_path / "h7-resumen.csv").exists()


def test_ratio_by_profile_uses_the_mean_of_the_models(tmp_path):
    ratio = h7_ratios_by_profile("completo", _folder(tmp_path))
    assert ratio["cociente"].iloc[0] == pytest.approx(0.85 / 0.95)


def test_slope_matrix_counts_streets_by_both_scores():
    unified = pd.DataFrame(
        {
            "ciudad": ["Albacete"] * 3 + ["Algeciras"],
            "id_tramo": ["a", "b", "c", "d"],
            "puntuacion_pendiente_global": [1.0, 1.0, 0.5, 1.0],
        }
    )
    slope = pd.DataFrame({"REFER": ["a", "b", "c", "d"], "cumple": [True, False, False, True]})
    matrix = slope_matrix(unified, slope)
    assert matrix.loc[1.0, 1.0] == 1 and matrix.loc[1.0, 0.1] == 1 and matrix.loc[0.5, 0.1] == 1
    assert matrix.to_numpy().sum() == 3
