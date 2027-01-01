import numpy as np
import pandas as pd
import pytest

import model_deneyi as md

N = 1700
GUN = pd.bdate_range("2019-01-01", periods=N)


def seri(r, getiri):
    c = 100 * np.exp(np.cumsum(getiri))
    o = np.r_[100, c[:-1]]
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.005, "Low": np.minimum(o, c) * .995,
                         "Close": c, "Volume": r.integers(1e6, 9e6, N).astype(float)}, index=GUN)


def dunya(sinyal, tohum=1, hisse=12):
    r = np.random.default_rng(tohum)
    piyasa = r.normal(0.0005, 0.012, N)
    f, b = {}, {}
    ceyrek = [f"{y}Q{q}" for y in range(2018, 2026) for q in range(1, 5)]
    for i in range(hisse):
        roa = pd.Series(r.normal(0, 0.05, len(ceyrek)), index=[md.yayin_tarihi(c) for c in ceyrek])
        etki = roa.reindex(GUN, method="ffill").fillna(0).to_numpy() * sinyal
        f[f"H{i:02}"] = seri(r, piyasa + etki + r.normal(0, 0.015, N))
        b[f"H{i:02}"] = pd.DataFrame({"b_roa": roa, "b_ozk": .4, "b_roa_fark": 0.0})
    m = {k: pd.Series(np.exp(np.cumsum(r.normal(0, .01, N))), index=GUN) for k in ("usd", "vix", "faiz")}
    return f, seri(r, piyasa), m, b


sessiz = lambda *a, **k: None


def test_rastgele_veride_sinyal_bulmaz():
    s = md.deney(*dunya(0), yaz=sessiz)
    assert s["karar"].startswith("HEDEF TUTMADI, işe yarar")
    assert .45 < s["gecti"]["tum"]["auc"] < .55


def test_gercek_sinyali_bulur():
    s = md.deney(*dunya(0.12), yaz=sessiz)
    assert s["gecti"]["tum"]["auc"] > .65 and s["karar"] == "HEDEF TUTTU"
    assert s["portfoy"]["model"] > s["portfoy"]["hepsi"]
    md.yazdir(s)


def test_ozellikler_gelecegi_gormez():
    f, e, m, b = dunya(0)
    k = 1000
    kes = lambda x: x[x.index <= GUN[k - 1]]
    tam = md.ozellikler(f["H00"], e, md.makro_tablo(m, e.index), b["H00"])
    kesik = md.ozellikler(kes(f["H00"]), kes(e), md.makro_tablo({a: kes(v) for a, v in m.items()}, kes(e).index), kes(b["H00"]))
    pd.testing.assert_frame_equal(tam.iloc[:k], kesik, check_freq=False)
    # Makro değer, kendi gününde değil ertesi gün görünür
    assert md.makro_tablo(m, e.index).m_vix.iloc[10] == m["vix"].iloc[9]


@pytest.mark.parametrize("kar,varlik,oz", [
    ("Ana Ortaklık Payları", "TOPLAM VARLIKLAR", "Özkaynaklar"),
    ("XXIII. NET DÖNEM KARI/ZARARI", "AKTİF TOPLAMI", "XVI. ÖZKAYNAKLAR")])
def test_bilanco(kar, varlik, oz):
    s = ["2023Q4", "2024Q2", "2024Q4"]
    g = pd.DataFrame([[1, 1, 1], [8, 5, 20]], index=["Satış Gelirleri", kar], columns=s)
    b = pd.DataFrame([[100, 100, 200], [40, 50, 100]], index=[varlik, oz], columns=s)
    x = md.bilanco_oranlari(g, b)
    assert x.b_roa.tolist() == pytest.approx([.08, .10, .10]) and x.b_ozk.iloc[-1] == .5
    assert x.b_roa_fark.iloc[-1] == pytest.approx(.02)
    assert x.index[0] == pd.Timestamp("2024-05-14")
