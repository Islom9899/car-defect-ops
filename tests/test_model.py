"""Model, versiyalar javoni va oylik nazorat."""
from pathlib import Path

import pytest

from defect import monitor, registry, train
from defect.data import load


def test_model_learns_and_is_tested_on_the_next_month_only(champion):
    model, month = registry.load(champion), load().query("month == '2022-12'")
    assert train.measure(model, month)["accuracy"] > 0.9
    month, shares = registry.passport(champion)
    assert month == "2022-12" and sum(shares.values()) == pytest.approx(1, abs=0.01)


def test_first_model_becomes_champion(champion):
    assert registry.version_of("champion") == champion and registry.version_of("previous") is None


def test_quiet_month_changes_nothing(champion):
    result = monitor.run_month("2023-01")
    assert result["reasons"] == "" and result["action"] == "o'zgarish yo'q" and result["new_words"] == ""
    assert monitor.retrain("2023-01") is None                         # sabab yo'q: Airflow'da "o'tkazib yuborildi"


def test_new_defect_is_noticed_and_next_month_the_model_knows_it(champion):
    first = monitor.run_month("2023-02")
    assert "iccu 60" in first["new_words"] and "tarkib o'zgardi" in first["reasons"]
    assert "rad etildi" in first["action"]                # eski oylarda ICCU yo'q: o'rganadigan narsa ham yo'q
    second = monitor.run_month("2023-03")
    assert "ishga tushdi" in second["action"] and second["accuracy"] < 0.8
    assert registry.version_of("previous") == champion and registry.version_of("champion") != champion


def test_model_that_saw_the_future_is_not_tested_on_the_past(champion):
    with pytest.raises(SystemExit, match="oldindan ko'rgan"):         # champion endi 2023-03 gacha o'rgangan
        monitor.check("2023-01")


def test_months_file_has_one_row_per_month(champion):
    monitor.run_month("2023-03")
    months = monitor.pd.read_csv(monitor.MONTHS_CSV).month.tolist()
    assert months == ["2023-01", "2023-02", "2023-03"]


def test_worse_model_is_refused(champion):
    before = registry.version_of("champion")
    assert not registry.gate("1", new=0.85, old=0.90)                 # hozirgisidan yomon
    assert not registry.gate("1", new=0.50, old=None)                 # chegaradan past
    assert registry.version_of("champion") == before


def test_rollback_returns_previous_model_only_once():
    a, _ = train.train("2022-12")
    b, _ = train.train("2022-12")
    registry.promote(a, "yaxshi")
    registry.promote(b, "yomon chiqdi")
    assert registry.rollback("aniqlik tushdi") == a == registry.version_of("champion")
    with pytest.raises(SystemExit):
        registry.rollback("yana bir marta")


def test_list_shows_which_version_is_champion(champion, capsys):
    registry.show()
    lines = capsys.readouterr().out.splitlines()
    marked = [line for line in lines if "champion" in line]
    assert len(marked) == 1 and marked[0].startswith(f"v{registry.version_of('champion')} ")


def test_psi_is_zero_for_same_shares_and_large_for_different():
    same = {"engine": 0.5, "brakes": 0.5}
    assert monitor.psi(same, same) == 0
    assert monitor.psi(same, {"engine": 0.9, "body": 0.1}) > 0.2


def test_downloaded_copy_of_the_model_is_deleted(champion, monkeypatch):
    folders, load_model = [], registry.mlflow.sklearn.load_model

    def watch(uri, dst_path=None):
        folders.append(dst_path)
        return load_model(uri, dst_path=dst_path)
    monkeypatch.setattr(registry.mlflow.sklearn, "load_model", watch)
    model = registry.load(champion)
    assert model.predict(["the brake pedal went to the floor"])[0] == "brakes"
    assert folders[0] and not Path(folders[0]).exists()               # har yuklash diskda 40 MB qoldirmasin
