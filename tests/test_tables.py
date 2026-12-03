"""Result tables are merged, so a partial run keeps the other rows."""

from evaluation.tables import merge_rows, read_rows, update_csv

KEY = ("excerpt", "pam", "target_kbps")


def row(ex, pam, rate, v):
    return {"excerpt": ex, "pam": pam, "target_kbps": rate, "value": v}


def test_partial_run_keeps_other_rows(tmp_path):
    path = tmp_path / "results.csv"
    main = [row(ex, p, r, 1) for ex in ("speech", "castanets")
            for p in ("baseline", "improved") for r in (64, 96, 128)]
    update_csv(path, main, KEY)
    update_csv(path, [row("speech", "variant", 64, 2)], KEY)
    rows = read_rows(path)
    assert len(rows) == len(main) + 1
    assert {(r["pam"]) for r in rows} == {"baseline", "improved", "variant"}


def test_rerun_replaces_matching_row_only(tmp_path):
    path = tmp_path / "results.csv"
    update_csv(path, [row("speech", "baseline", 64, 1), row("speech", "baseline", 96, 1)], KEY)
    update_csv(path, [row("speech", "baseline", 64, 9)], KEY)
    rows = {(r["target_kbps"]): r["value"] for r in read_rows(path)}
    assert rows == {"64": "9", "96": "1"}


def test_report_order():
    rows = merge_rows([], [row("castanets", "baseline", 64, 0), row("speech", "variant", 64, 0),
                           row("speech", "improved", 128, 0), row("speech", "baseline", 96, 0),
                           row("speech", "baseline", 64, 0)], KEY)
    assert [(r["excerpt"], r["pam"], r["target_kbps"]) for r in rows] == [
        ("speech", "baseline", 64), ("speech", "baseline", 96), ("speech", "improved", 128),
        ("speech", "variant", 64), ("castanets", "baseline", 64)]


def test_new_columns_are_kept(tmp_path):
    path = tmp_path / "t.csv"
    update_csv(path, [row("speech", "baseline", 64, 1)], KEY)
    update_csv(path, [{**row("speech", "variant", 64, 1), "extra": 5}], KEY)
    rows = read_rows(path)
    assert rows[0]["extra"] == "" and rows[1]["extra"] == "5"
