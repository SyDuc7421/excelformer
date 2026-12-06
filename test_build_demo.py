import json

import build_demo as bd


def r(pair):
    return (round(pair[0], 2), round(pair[1], 2))


def ranks(rows):
    return {x["model"]: x for x in rows}


DATA = bd.build_data()


def test_exp1_ranks():
    col = DATA["exp1"]["columns"]["Feat-Mix (d)"]
    rows = ranks(col)
    assert r(rows["ExcelFormer"]["our"]) == (3.59, 2.27)
    assert r(rows["CatBoost (t)"]["our"]) == (4.01, 2.84)
    assert DATA["exp1"]["n"] == 48
    assert len(DATA["exp1"]["datasets"]) == 48
    assert "[openml]The-Office-Dataset" in DATA["exp1"]["datasets"]
    assert "[openml]Forest-Fire-Area" not in DATA["exp1"]["datasets"]
    assert len(DATA["exp1"]["datasets"]["[UCI]Breast Cancer Coimbra"]["models"]) == 15


def test_exp34():
    arch = ranks(DATA["exp3"]["rows"])
    assert r(arch["+ SPA"]["small"]) == (2.92, 1.48)
    assert arch["+ SPA"]["wtl_small"][0] == 31 and sum(arch["+ SPA"]["wtl_small"]) == 48
    da = ranks(DATA["exp4"]["rows"]["ExcelFormer"])
    assert r(da["Hid-Mix"]["large"]) == (2.00, 1.22)


def test_exp2_five_complete_datasets():
    e = DATA["exp2"]
    assert sorted(e["datasets"]) == ["Brazilian_houses", "california", "credit", "eye", "house", "sulfur"]
    rows = ranks(e["rank"])
    assert r(rows["CatBoost (t)"]["our"]) == (1.67, 0.82)
    assert r(rows["ExcelFormer Fully Tuned (t)"]["our"]) == (4.75, 2.82)
    assert len(rows) == 10
    assert all(len(v) == 10 for v in e["scores"].values())


def test_load_runs_skips_missing_and_empty(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("dataset,model,seed,test\nd,m,0,0.5\nd,m,1,\n")
    runs = bd.load_runs([str(p), str(tmp_path / "missing.csv")])
    assert len(runs) == 1


def test_verify():
    bd.verify(DATA)


def test_html_offline():
    html = bd.render(DATA, open(bd.TEMPLATE, encoding="utf-8").read())
    stripped = html.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in stripped and "https://" not in stripped
    assert "/*DATA*/null" not in html
    assert html.count("</script>") == 1
    assert "[UCI]Breast Cancer Coimbra" in html
    assert "<\\/" in bd.render({"x": "</script>"}, "/*DATA*/null")
    json.dumps(DATA, allow_nan=False)


def test_float_noise_is_a_tie():
    runs = bd.pd.DataFrame({"dataset": ["d"] * 2, "model": ["a", "b"], "seed": [0, 0], "test": [0.1 + 0.2, 0.3]})
    ranks = bd.means(runs, ["a", "b"]).rank(axis=1, ascending=False)
    assert ranks.loc["d"].tolist() == [1.5, 1.5]


def test_report_numbers_use_average_ties():
    bd.verify(DATA)  # strict: within rounding of the report
    arch = ranks(DATA["exp3"]["rows"])
    assert r(arch["Full model"]["small"]) == (3.45, 1.80)
    da = ranks(DATA["exp4"]["rows"]["ExcelFormer"])
    assert r(da["Feat-Mix"]["small"]) == (2.71, 1.39)
    assert "differs" not in DATA
