"""Sinyal puanı, geçmiş testi ve giriş koşulları. Puan bir olasılık değildir; olasılık test.py'de ölçülür."""
import numpy as np
import pandas as pd

from gostergeler import hesapla

AL, SAT = 65, 40        # puan AL'a çıkınca gir, SAT'a inince çık
MALIYET = 0.002         # işlem başına komisyon + fiyat kayması (%0,2)
VADE = 10               # tahmin ufku: işlem günü

# Aynı aileden göstergeler birbirinin kopyası gibi davranır. Bu yüzden önce aile içinde
# ortalama alınır, sonra aileler ağırlıklandırılır. Ağırlıklar elle seçildi, optimize edilmedi.
AGIRLIK = {"Trend": 30, "Momentum": 20, "Aşırı alım/satım": 15, "Hacim": 15, "Piyasa": 20}


def oylar(d, endeks=None):
    """[(aile, gösterge, artı koşulu, eksi koşulu)]"""
    c = d.Close
    L = [
        ("Trend", "Fiyat / SMA 50", c > d.SMA50, c < d.SMA50),
        ("Trend", "SMA 20 / SMA 50", d.SMA20 > d.SMA50, d.SMA20 < d.SMA50),
        ("Trend", "Fiyat / SMA 200", c > d.SMA200, c < d.SMA200),
        ("Trend", "EMA 12 / EMA 26", d.EMA12 > d.EMA26, d.EMA12 < d.EMA26),
        ("Trend", "ADX + DI", (d.ADX > 20) & (d.DIP > d.DIN), (d.ADX > 20) & (d.DIP < d.DIN)),
        ("Trend", "Supertrend", d.ST > 0, d.ST < 0),
        ("Trend", "Parabolic SAR", d.PSAR > 0, d.PSAR < 0),
        ("Trend", "Ichimoku bulutu", c > d.BULUT_U, c < d.BULUT_A),
        ("Trend", "Aroon", d.AROON > 50, d.AROON < -50),
        ("Trend", "Donchian kırılımı", c > d.DON_U, c < d.DON_A),
        ("Momentum", "MACD", d.MACD > d.MACD_S, d.MACD < d.MACD_S),
        ("Momentum", "ROC (12)", d.ROC > 0, d.ROC < 0),
        ("Momentum", "TRIX", d.TRIX > 0, d.TRIX < 0),
        ("Momentum", "Awesome Oscillator", d.AO > 0, d.AO < 0),
        ("Aşırı alım/satım", "RSI (14)", d.RSI < 30, d.RSI > 70),
        ("Aşırı alım/satım", "Stokastik", d.STOK < 20, d.STOK > 80),
        ("Aşırı alım/satım", "Stokastik RSI", d.SRSI < 20, d.SRSI > 80),
        ("Aşırı alım/satım", "Williams %R", d.WR < -80, d.WR > -20),
        ("Aşırı alım/satım", "CCI", d.CCI < -100, d.CCI > 100),
        ("Aşırı alım/satım", "Bollinger", c < d.BB_A, c > d.BB_U),
        ("Aşırı alım/satım", "Keltner", c < d.KEL_A, c > d.KEL_U),
        ("Aşırı alım/satım", "MFI", d.MFI < 20, d.MFI > 80),
        ("Hacim", "OBV", d.OBV > d.OBV_O, d.OBV < d.OBV_O),
        ("Hacim", "CMF", d.CMF > 0.05, d.CMF < -0.05),
        ("Hacim", "VWAP (20 gün)", c > d.VWAP, c < d.VWAP),
        ("Hacim", "Yüksek hacimli gün", (d.Volume > 1.5 * d.HACIM20) & (c > c.shift()),
         (d.Volume > 1.5 * d.HACIM20) & (c < c.shift())),
    ]
    if endeks is not None:
        e = endeks.Close.reindex(d.index, method="ffill")
        x = endeks.Close
        s50 = x.rolling(50).mean().reindex(d.index, method="ffill")
        s200 = x.rolling(200).mean().reindex(d.index, method="ffill")
        goreli = c / e
        g50 = goreli.rolling(50).mean()
        L += [
            ("Piyasa", "BIST 100 / SMA 50", e > s50, e < s50),
            ("Piyasa", "BIST 100 / SMA 200", e > s200, e < s200),
            ("Piyasa", "Endekse göre güç", goreli > g50, goreli < g50),
        ]
    return L


def puanla(d, L):
    aile = {}
    for ad, _, arti, eksi in L:
        aile.setdefault(ad, []).append(arti.astype(int) - eksi.astype(int))
    toplam = sum(AGIRLIK[a] for a in aile)
    p = sum(AGIRLIK[a] * sum(x) / len(x) for a, x in aile.items()) / toplam
    return (50 + 50 * p).where(d.SMA50.notna())


def destek_direnc(d, pencere=5, gun=250):
    s, g = d.tail(gun), 2 * pencere + 1
    fiyat = s.Close.iloc[-1]
    dip = s.Low[s.Low == s.Low.rolling(g, center=True).min()]
    tepe = s.High[s.High == s.High.rolling(g, center=True).max()]
    alt, ust = dip[dip < fiyat], tepe[tepe > fiyat]
    return (float(alt.max()) if len(alt) else None, float(ust.min()) if len(ust) else None)


def backtest(d, puan):
    """Gün sonu puanıyla karar verir, işlemi ERTESİ GÜN açılışında yapar."""
    gecerli = puan.first_valid_index()
    if gecerli is None:
        return None
    d, puan = d.loc[gecerli:], puan.loc[gecerli:]
    if len(d) < 30:
        return None
    acilis, kapanis, p = d.Open.values, d.Close.values, puan.values
    nakit, adet, giris, islemler, egri = 1.0, 0.0, 0.0, [], [1.0]
    for i in range(1, len(d)):
        if adet == 0 and p[i - 1] >= AL:
            giris = nakit
            adet, nakit = nakit * (1 - MALIYET) / acilis[i], 0.0
        elif adet > 0 and p[i - 1] <= SAT:
            nakit, adet = adet * acilis[i] * (1 - MALIYET), 0.0
            islemler.append(nakit / giris - 1)
        egri.append(nakit + adet * kapanis[i])
    acik = bool(adet > 0)
    if acik:
        egri[-1] = adet * kapanis[-1] * (1 - MALIYET)
        islemler.append(egri[-1] / giris - 1)
    bekle = np.r_[1.0, kapanis[1:] / acilis[1] * (1 - MALIYET)]
    bekle[-1] *= 1 - MALIYET

    def dusus(e):
        e = np.asarray(e)
        return round(float((e / np.maximum.accumulate(e) - 1).min() * 100), 1)

    return {
        "baslangic": d.index[0].strftime("%Y-%m-%d"), "bitis": d.index[-1].strftime("%Y-%m-%d"),
        "strateji": round(float(egri[-1] - 1) * 100, 1), "al_bekle": round(float(bekle[-1] - 1) * 100, 1),
        "strateji_dusus": dusus(egri), "al_bekle_dusus": dusus(bekle),
        "islem": len(islemler), "acik_islem": acik,
        "kazanan": round(100 * sum(x > 0 for x in islemler) / len(islemler)) if islemler else None,
    }


def piyasa_durumu(endeks):
    """BIST 100'ün genel havası."""
    c = endeks.Close
    s50, s200 = c.rolling(50).mean().iloc[-1], c.rolling(200).mean().iloc[-1]
    son = c.iloc[-1]
    getiri = c.pct_change()
    oynaklik = getiri.tail(20).std() * 100
    normal = getiri.tail(250).std() * 100
    maddeler = [
        {"metin": "BIST 100, 50 günlük ortalamanın üstünde", "olumlu": bool(son > s50)},
        {"metin": "BIST 100, 200 günlük ortalamanın üstünde", "olumlu": bool(son > s200)},
        {"metin": "Son 20 günde endeks yükselmiş", "olumlu": bool(son > c.iloc[-21])},
        {"metin": "Oynaklık normalin çok üstünde değil", "olumlu": bool(oynaklik < 1.3 * normal)},
    ]
    n = sum(m["olumlu"] for m in maddeler)
    return {"durum": "Elverişli" if n == 4 else "Karışık" if n >= 2 else "Elverişsiz", "maddeler": maddeler,
            "endeks": round(float(son), 2), "gun20": round(float(son / c.iloc[-21] - 1) * 100, 2),
            "tarih": endeks.index[-1].strftime("%Y-%m-%d")}


def giris_kosullari(d, puan, piyasa, direnc, test):
    """Koşul listesi. Test hedefi tutturmadıysa sonuç asla 'uygun' olmaz."""
    son = d.iloc[-1]
    m = [
        {"metin": "Genel piyasa elverişsiz değil", "olumlu": None if not piyasa else piyasa["durum"] != "Elverişsiz"},
        {"metin": f"Puan {AL} veya üstünde", "olumlu": bool(puan >= AL)},
        {"metin": "RSI aşırı alımda değil (70 altı)", "olumlu": bool(son.RSI < 70)},
        {"metin": "Yakın dirence en az 1 günlük normal hareket var",
         "olumlu": True if direnc is None else bool(direnc - son.Close >= son.ATR)},
        {"metin": "BIST 30 testinde hedef doğruluk tutmuş", "olumlu": None if not test else bool(test["hedef_tuttu"])},
    ]
    teknik = all(x["olumlu"] for x in m[:4])
    if not teknik:
        sonuc = "Koşullar uygun değil"
    elif m[4]["olumlu"]:
        sonuc = "Koşullar uygun"
    else:
        sonuc = "Teknik koşullar uygun, ama puan " + ("henüz test edilmedi" if test is None else "testte kanıtlanamadı")
    return {"sonuc": sonuc, "maddeler": m}


def analiz_et(df, kapanmis, endeks=None, test=None):
    """df: grafik ve güncel fiyat için; kapanmis: puan için, yalnızca tamamlanmış günler."""
    d = hesapla(kapanmis)
    L = oylar(d, endeks)
    p = puanla(d, L)
    destek, direnc = destek_direnc(d)
    say = lambda x: None if x is None or pd.isna(x) else round(float(x), 2)
    puan = None if pd.isna(p.iloc[-1]) else round(float(p.iloc[-1]))
    piyasa = piyasa_durumu(endeks) if endeks is not None and len(endeks) > 200 else None
    son = d.iloc[-1]
    g = hesapla(df).tail(120)
    return {
        "tarih": df.index[-1].strftime("%Y-%m-%d"), "puan_tarihi": d.index[-1].strftime("%Y-%m-%d"),
        "gun_acik": len(df) > len(kapanmis), "fiyat": say(df.Close.iloc[-1]),
        "degisim": say((df.Close.iloc[-1] / df.Close.iloc[-2] - 1) * 100), "puan": puan,
        "durum": "Veri az" if puan is None else "Olumlu" if puan >= AL else "Olumsuz" if puan <= SAT else "Nötr",
        "oylar": [{"aile": a, "ad": ad, "oy": 1 if arti.iloc[-1] else -1 if eksi.iloc[-1] else 0}
                  for a, ad, arti, eksi in L],
        "agirlik": AGIRLIK, "piyasa_var": endeks is not None, "piyasa": piyasa,
        "giris": None if puan is None else giris_kosullari(d, puan, piyasa, direnc, test),
        "seviye": {"rsi": say(son.RSI), "adx": say(son.ADX), "destek": say(destek), "direnc": say(direnc),
                   "atr_yuzde": say(son.ATR / son.Close * 100)},
        "backtest": backtest(d, p),
        "mumlar": [{"o": say(r.Open), "h": say(r.High), "l": say(r.Low), "c": say(r.Close),
                    "s20": say(r.SMA20), "s50": say(r.SMA50)} for r in g.itertuples()],
    }
