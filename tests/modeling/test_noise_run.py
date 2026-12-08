import pandas as pd
import pytest
from typer.testing import CliRunner

from urban_accessibility_ml.modeling import noise_run
from urban_accessibility_ml.modeling.noise import FOLD_COLUMNS
from urban_accessibility_ml.modeling.noise_run import NOISE_FILE, app, run_noise_grid

BEST = {"mixed/both/0|cruces,mobiliario|dummy": {}}


@pytest.fixture
def best_params_file(tmp_path):
    path = tmp_path / "best_params.json"
    path.write_text('{"a": {}}')
    return path


@pytest.fixture
def fake_run_noise(monkeypatch):
    """run_noise replaced by a fast fake (one fold, two repetitions) that records its calls."""
    calls = []

    def fake(df, hyperparameters, **grid):
        calls.append(grid)
        rows = [["mixed", "both", 0, 0.5, r, 0.8, 0.6 - 0.2 * r] for r in range(2)]
        table = pd.DataFrame(rows, columns=FOLD_COLUMNS)
        return table.assign(conjunto="calle", perfil="global", modelo="lightgbm")

    monkeypatch.setattr(noise_run, "run_noise", fake)
    return calls


def test_writes_the_summary(city_df, fake_run_noise, best_params_file, tmp_path):
    path = tmp_path / "ruido.csv"
    run_noise_grid(city_df, best_params_file, path)
    result = pd.read_csv(path)
    assert len(result) == 1  # one case, model and level
    assert result["f1_con_ruido_media"].iloc[0] == pytest.approx(0.5)  # mean of 0.6 and 0.4
    assert result["perdida_pct"].iloc[0] == pytest.approx((1 - 0.5 / 0.8) * 100)


def test_runs_everything_by_default_and_passes_the_grid_when_given(
    city_df, fake_run_noise, best_params_file, tmp_path
):
    run_noise_grid(city_df, best_params_file, tmp_path / "a.csv")
    run_noise_grid(city_df, best_params_file, tmp_path / "b.csv", strategies=["mixed"])
    assert fake_run_noise == [{}, {"strategies": ["mixed"]}]


def test_passes_the_levels_to_run_noise(city_df, fake_run_noise, best_params_file, tmp_path):
    run_noise_grid(city_df, best_params_file, tmp_path / "a.csv", levels=[0.1, 0.001])
    assert fake_run_noise == [{"levels": [0.1, 0.001]}]


def test_refuses_to_overwrite_and_does_not_run(
    city_df, fake_run_noise, best_params_file, tmp_path
):
    path = tmp_path / "ruido.csv"
    path.write_text("keep me")
    with pytest.raises(FileExistsError, match="--overwrite"):
        run_noise_grid(city_df, best_params_file, path)
    assert fake_run_noise == []  # checked before the long run
    assert path.read_text() == "keep me"


def test_overwrites_when_asked(city_df, fake_run_noise, best_params_file, tmp_path):
    path = tmp_path / "ruido.csv"
    path.write_text("old")
    run_noise_grid(city_df, best_params_file, path, overwrite=True)
    assert len(pd.read_csv(path)) == 1


def test_missing_best_params_fails_before_running(city_df, fake_run_noise, tmp_path):
    with pytest.raises(FileNotFoundError):
        run_noise_grid(city_df, tmp_path / "missing.json", tmp_path / "ruido.csv")
    assert fake_run_noise == []


def test_the_file_is_in_reports_results():
    assert NOISE_FILE.parent.name == "results"
    assert NOISE_FILE.name == "ruido.csv"


class TestCommand:
    @pytest.fixture
    def calls(self, city_df, tmp_path, monkeypatch):
        path = tmp_path / "streets.csv"
        city_df.reset_index(drop=True).to_csv(path, index=False)
        monkeypatch.setattr(noise_run, "UNIFIED_FILE", path)
        calls = []
        monkeypatch.setattr(noise_run, "run_noise_grid", lambda df, **kw: calls.append(kw))
        return calls

    def test_passes_overwrite_and_only_the_options_given(self, calls):
        result = CliRunner().invoke(
            app,
            [
                "--overwrite",
                "--model",
                "lightgbm",
                "--model",
                "random_forest",
                "--profile",
                "global",
            ],
        )
        assert result.exit_code == 0, result.output
        assert calls == [
            {
                "overwrite": True,
                "model_names": ["lightgbm", "random_forest"],
                "profiles": ["global"],
            }
        ]

    def test_passes_the_levels_and_the_output_file(self, calls, tmp_path):
        output = tmp_path / "minimo.csv"
        args = ["--level", "0.1", "--level", "0.001", "--output", str(output)]
        assert CliRunner().invoke(app, args).exit_code == 0
        assert calls == [{"overwrite": False, "levels": [0.1, 0.001], "path": output}]

    def test_without_options_it_passes_no_grid(self, calls):
        assert CliRunner().invoke(app, []).exit_code == 0
        assert calls == [{"overwrite": False}]

    @pytest.mark.parametrize("error", [FileExistsError("exists"), FileNotFoundError("missing")])
    def test_fails_with_exit_code_1_if_a_file_exists_or_is_missing(
        self, calls, monkeypatch, error
    ):
        def fail(df, **kw):
            raise error

        monkeypatch.setattr(noise_run, "run_noise_grid", fail)
        assert CliRunner().invoke(app, []).exit_code == 1
