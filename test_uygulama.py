import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import analiz
import dogruluk
import haber
import main
import veri
from gostergeler import hesapla

istemci = TestClient(main.app)


@pytest.fixture(autouse=True)
def temiz(tmp_path, monkeypatch):
    monkeypatch.setattr(veri, "DB", tmp_path / "t.db")
    monkeypatch.delenv("ORNEK_VERI", raising=False)
    haber._bellek.clear()
    main.test.update(durum="yok", sonuc=None, hata=None, biten=0)


def bozuk(*_):
    raise ConnectionError("yok")


def ornek(kod):
    return veri.temizle(veri._ornek(kod))


def test_yedek_kaynak_ve_onbellek(monkeypatch):
    monkeypatch.setattr(veri, "KAYNAKLAR", [("a", bozuk), ("b", veri._ornek)])
    df, b = veri.getir("THYAO")
    assert b["kaynak"] == "b"
    monkeypatch.setattr(veri, "KAYNAKLAR", [("a", bozuk)])
    df2, b2 = veri.getir("THYAO")
    assert not b2["eski"]
    pd.testing.assert_frame_equal(df, df2, check_freq=False)
    monkeypatch.setattr(veri, "OMUR_SN", 0)
    assert veri.getir("THYAO")[1]["eski"]


def test_kaynak_yoksa_uydurma_veri_gelmez(monkeypatch):
    monkeypatch.setattr(veri, "KAYNAKLAR", [("a", bozuk)])
    assert istemci.get("/api/hisse/THYAO").status_code == 502
    assert istemci.get("/api/piyasa").status_code == 502


def test_seans_surerken_bugun_cikarilir():
    df = ornek("THYAO").iloc[:100]
    gun = df.index[-1].tz_localize("Europe/Istanbul")
    an = lambda s, d: (gun + pd.Timedelta(hours=s, minutes=d)).timestamp()
    assert len(veri.kapanmis_gunler(df, an(12, 0))) == 99
    assert len(veri.kapanmis_gunler(df, an(18, 30))) == 100
    assert len(veri.kapanmis_gunler(df, an(33, 0))) == 100


def test_hicbir_gosterge_gelecegi_gormez():
    df, e = ornek("GARAN"), ornek("XU100")
    pd.testing.assert_frame_equal(hesapla(df).iloc[:700], hesapla(df.iloc[:700]))
    d1, d2 = hesapla(df), hesapla(df.iloc[:700])
    p1 = analiz.puanla(d1, analiz.oylar(d1, e))
    p2 = analiz.puanla(d2, analiz.oylar(d2, e.iloc[:700]))
    pd.testing.assert_series_equal(p1.iloc[:700], p2)


def test_gosterge_yonleri():
    n = 300
    f = pd.Series(100 * 1.005 ** np.arange(n), index=pd.bdate_range("2024-01-01", periods=n))
    df = pd.DataFrame({"Open": f, "High": f * 1.01, "Low": f * .99, "Close": f * 1.005, "Volume": 1000.0})
    son = hesapla(df).iloc[-1]
    assert son.RSI == 100 and son.ST == 1 and son.PSAR == 1 and son.AROON == 100
    assert son.DIP > son.DIN and son.ADX > 50 and son.MACD > 0 and son.MFI == 100
    ters = df.iloc[::-1].set_index(df.index)
    son = hesapla(ters).iloc[-1]
    assert son.RSI == 0 and son.ST == -1 and son.PSAR == -1 and son.AROON == -100 and son.DIN > son.DIP


def test_backtest_elle_hesap():
    f = np.full(40, 100.0)
    f[11:] = 110
    df = pd.DataFrame({"Open": f, "High": f, "Low": f, "Close": f, "Volume": 1.0},
                      index=pd.bdate_range("2025-01-01", periods=40))
    p = pd.Series(50.0, index=df.index)
    p.iloc[4], p.iloc[19] = 80, 20
    b = analiz.backtest(df, p)
    assert b["strateji"] == pytest.approx((1.1 * (1 - analiz.MALIYET) ** 2 - 1) * 100, abs=0.06)
    assert b["al_bekle"] == b["strateji"] and b["islem"] == 1 and b["kazanan"] == 100


def test_ileri_getiri_elle():
    df, e = ornek("GARAN"), ornek("XU100")
    t = dogruluk.ornekler(df, e)
    i = df.index.get_loc(t.index[100])
    assert t.getiri.iloc[100] == pytest.approx(df.Close.iloc[i + 10] / df.Open.iloc[i + 1] - 1)
    assert t.index[-1] == df.index[-11]


def test_rastgele_veride_hedef_tutmaz():
    r = dogruluk.olc({k: ornek(k) for k in veri.YEDEK_BIST30[:12]}, ornek("XU100"))
    assert not r["hedef_tuttu"]
    assert all(35 < x["yukselme"] < 70 for x in r["eski"] if x["n"] > 500)


def test_tam_akis(monkeypatch):
    monkeypatch.setenv("ORNEK_VERI", "1")
    assert istemci.get("/api/hisse/a!").status_code == 400
    r = istemci.get("/api/hisse/bimas").json()
    assert r["kod"] == "BIMAS" and 0 <= r["puan"] <= 100 and len(r["oylar"]) == 29 and r["olcum"] is None
    istemci.post("/api/test")
    for _ in range(300):
        t = istemci.get("/api/test").json()
        if t["durum"] != "calisiyor":
            break
        time.sleep(.2)
    assert t["durum"] == "bitti", t["hata"]
    r = istemci.get("/api/hisse/BIMAS").json()
    assert r["olcum"] and r["giris"]["sonuc"] != "Koşullar uygun"


def test_endeks_yoksa_yine_calisir():
    df = ornek("GARAN")
    r = analiz.analiz_et(df, df)
    assert not r["piyasa_var"] and len(r["oylar"]) == 26 and 0 <= r["puan"] <= 100
    assert analiz.analiz_et(df.tail(65), df.tail(65))["backtest"] is None


def test_haber(monkeypatch):
    t = pd.Timestamp.now(tz="UTC").strftime("%a, %d %b %Y %H:%M:%S GMT")
    xml = f"""<rss><channel><item><title>THYAO BİLANÇO açıkladı</title><link>https://a.com/1</link><pubDate>{t}</pubDate><source>A</source></item>
    <item><title>Kötü</title><link>javascript:alert(1)</link><pubDate>{t}</pubDate></item><item><title>Tarihsiz</title></item></channel></rss>"""
    m = haber.ayikla(xml)
    assert len(m) == 2 and m[0]["dikkat"] and m[1]["url"] == ""
    monkeypatch.setattr(haber, "google", lambda q: m)
    monkeypatch.setattr(haber, "kap", bozuk)
    r = haber.getir("THYAO")
    assert len(r["haberler"]) == 2 and r["ulasilamayan"] == ["KAP"]
