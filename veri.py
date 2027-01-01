"""Gerçek BIST verisini çeker: önce yfinance, olmazsa borsapy. Sonuç SQLite'ta saklanır."""
import io
import logging
import os
import sqlite3
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("veri")
DB = Path(__file__).with_name("onbellek.db")
OMUR_SN = 30 * 60
SUTUNLAR = ["Open", "High", "Low", "Close", "Volume"]


class VeriYok(Exception):
    pass


def temizle(df):
    if df is None or df.empty:
        raise VeriYok("kaynak boş döndü")
    df = df[SUTUNLAR].astype(float)
    df.index = pd.to_datetime([pd.Timestamp(t).strftime("%Y-%m-%d") for t in df.index])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).fillna({"Volume": 0})
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    if len(df) < 60:
        raise VeriYok("yeterli geçmiş veri yok (en az 60 gün gerekli)")
    return df


# Endeks bileşenleri üç ayda bir değişir. Canlı liste alınamazsa bu yedek liste kullanılır.
YEDEK_BIST30 = ("AKBNK ASELS BIMAS EKGYO ENKAI EREGL FROTO GARAN GUBRF ISCTR KCHOL KRDMD MGROS PETKM PGSUS "
                "SAHOL SASA SISE TAVHL TCELL THYAO TOASO TTKOM TUPRS YKBNK ARCLK ASTOR KOZAL HEKTS ALARK").split()


def bist30():
    if os.getenv("ORNEK_VERI") != "1":
        try:
            import borsapy as bp
            liste = list(bp.Index("XU030").component_symbols)
            if len(liste) >= 25:
                return liste, "güncel"
        except Exception as e:
            log.warning("BIST 30 listesi: %s", e)
    return YEDEK_BIST30, "yedek"


def kapanmis_gunler(df, zaman):
    """Seans sürerken bugünün mumu eksiktir. 18:30'dan önce çekildiyse bugünü çıkarır."""
    an = pd.Timestamp(zaman, unit="s", tz="Europe/Istanbul")
    if df.index[-1].date() == an.date() and (an.hour, an.minute) < (18, 30):
        return df.iloc[:-1]
    return df


def _yfinance(kod):
    import yfinance as yf
    return yf.Ticker(f"{kod}.IS").history(period="5y")


def _borsapy(kod):
    import borsapy as bp
    return (bp.Index(kod) if kod == "XU100" else bp.Ticker(kod)).history(period="5y")


def _ornek(kod):
    """Uydurma veri. Yalnızca ORNEK_VERI=1 iken kullanılır, asla sessizce devreye girmez."""
    r = np.random.default_rng(zlib.crc32(kod.encode()))
    n = 1250
    kapanis = 100 * np.exp(np.cumsum(r.normal(0.0006, 0.022, n)))
    acilis = np.r_[100, kapanis[:-1]] * np.exp(r.normal(0, 0.005, n))
    return pd.DataFrame({
        "Open": acilis,
        "High": np.maximum(acilis, kapanis) * (1 + abs(r.normal(0, 0.008, n))),
        "Low": np.minimum(acilis, kapanis) * (1 - abs(r.normal(0, 0.008, n))),
        "Close": kapanis, "Volume": r.integers(1_000_000, 9_000_000, n),
    }, index=pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n))


KAYNAKLAR = [("yfinance", _yfinance), ("borsapy", _borsapy)]


def _baglan():
    c = sqlite3.connect(DB, timeout=10)
    c.execute("CREATE TABLE IF NOT EXISTS fiyat(kod TEXT PRIMARY KEY, zaman REAL, kaynak TEXT, veri TEXT)")
    return c


def getir(kod):
    """(DataFrame, bilgi) döndürür. bilgi: kaynak, çekilme zamanı, eski mi."""
    if os.getenv("ORNEK_VERI") == "1":
        return temizle(_ornek(kod)), {"kaynak": "ÖRNEK (gerçek değil)", "zaman": time.time(), "eski": False}

    c = _baglan()
    try:
        satir = c.execute("SELECT zaman, kaynak, veri FROM fiyat WHERE kod=?", (kod,)).fetchone()
        if satir and time.time() - satir[0] < OMUR_SN:
            return _oku(satir[2]), {"kaynak": satir[1], "zaman": satir[0], "eski": False}

        hatalar = []
        for ad, cek in KAYNAKLAR:
            try:
                df = temizle(cek(kod))
            except Exception as e:
                log.warning("%s %s: %s", ad, kod, e)
                hatalar.append(f"{ad}: {type(e).__name__}")
                continue
            simdi = time.time()
            with c:
                c.execute("REPLACE INTO fiyat VALUES(?,?,?,?)", (kod, simdi, ad, df.to_csv()))
            return df, {"kaynak": ad, "zaman": simdi, "eski": False}

        if satir:  # kaynaklar kapalı: son bilinen veriyi "eski" etiketiyle ver
            return _oku(satir[2]), {"kaynak": satir[1], "zaman": satir[0], "eski": True}
        raise VeriYok(f"{kod} verisi alınamadı ({', '.join(hatalar)})")
    finally:
        c.close()


def _oku(metin):
    return pd.read_csv(io.StringIO(metin), index_col=0, parse_dates=True)
