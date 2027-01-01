"""Teknik göstergeler. Hepsi yalnızca o güne kadarki veriyi kullanır, geleceği görmez."""
import numpy as np
import pandas as pd


def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(s, n):
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def bol(a, b):
    return a / b.replace(0, np.nan)


def _supertrend(h, l, c, atr, k=3.0):
    orta = (h + l) / 2
    ust, alt = (orta + k * atr).values.copy(), (orta - k * atr).values.copy()
    kap, yon = c.values, np.zeros(len(c))
    for i in range(1, len(c)):
        if np.isnan(ust[i - 1]):
            continue
        if ust[i] > ust[i - 1] and kap[i - 1] <= ust[i - 1]:
            ust[i] = ust[i - 1]
        if alt[i] < alt[i - 1] and kap[i - 1] >= alt[i - 1]:
            alt[i] = alt[i - 1]
        onceki = yon[i - 1] or 1
        yon[i] = 1 if kap[i] > ust[i - 1] else -1 if kap[i] < alt[i - 1] else onceki
    return pd.Series(yon, index=c.index)


def _psar(h, l, adim=0.02, tavan=0.2):
    h_, l_ = h.values, l.values
    yon, sar, uc, af = 1, l_[0], h_[0], adim
    sonuc = np.zeros(len(h_))
    for i in range(1, len(h_)):
        sar += af * (uc - sar)
        onceki = slice(max(0, i - 2), i)
        if yon > 0:
            sar = min(sar, l_[onceki].min())
            if l_[i] < sar:
                yon, sar, uc, af = -1, uc, l_[i], adim
            elif h_[i] > uc:
                uc, af = h_[i], min(af + adim, tavan)
        else:
            sar = max(sar, h_[onceki].max())
            if h_[i] > sar:
                yon, sar, uc, af = 1, uc, h_[i], adim
            elif l_[i] < uc:
                uc, af = l_[i], min(af + adim, tavan)
        sonuc[i] = yon
    return pd.Series(sonuc, index=h.index)


def hesapla(df):
    d = df.copy()
    o, h, l, c, v = (d[x] for x in ("Open", "High", "Low", "Close", "Volume"))
    onceki, tip = c.shift(), (h + l + c) / 3
    fark = c.diff()

    # Trend
    for n in (20, 50, 200):
        d[f"SMA{n}"] = c.rolling(n).mean()
    d["EMA12"], d["EMA26"] = ema(c, 12), ema(c, 26)
    tr = pd.concat([h - l, (h - onceki).abs(), (l - onceki).abs()], axis=1).max(axis=1)
    d["ATR"] = wilder(tr, 14)
    yuk, asa = h.diff(), -l.diff()
    d["DIP"] = 100 * bol(wilder(yuk.where((yuk > asa) & (yuk > 0), 0.0), 14), d.ATR)
    d["DIN"] = 100 * bol(wilder(asa.where((asa > yuk) & (asa > 0), 0.0), 14), d.ATR)
    d["ADX"] = wilder(100 * bol((d.DIP - d.DIN).abs(), d.DIP + d.DIN), 14)
    d["ST"] = _supertrend(h, l, c, wilder(tr, 10))
    d["PSAR"] = _psar(h, l)
    ort = lambda n: (h.rolling(n).max() + l.rolling(n).min()) / 2
    a, b = ((ort(9) + ort(26)) / 2).shift(26), ort(52).shift(26)
    d["BULUT_U"], d["BULUT_A"] = np.maximum(a, b), np.minimum(a, b)
    d["AROON"] = (h.rolling(26).apply(np.argmax, raw=True) - l.rolling(26).apply(np.argmin, raw=True)) * 4

    # Momentum
    d["MACD"] = ema(c, 12) - ema(c, 26)
    d["MACD_S"] = d.MACD.ewm(span=9, adjust=False, min_periods=9).mean()
    d["ROC"] = c.pct_change(12) * 100
    d["TRIX"] = ema(ema(ema(c, 15), 15), 15).pct_change() * 100
    medyan = (h + l) / 2
    d["AO"] = medyan.rolling(5).mean() - medyan.rolling(34).mean()

    # Aşırı alım / satım
    art, eks = wilder(fark.clip(lower=0), 14), wilder(-fark.clip(upper=0), 14)
    top = art + eks
    d["RSI"] = (100 * art / top).where(top > 0, 50).where(top.notna())
    enu, ena = h.rolling(14).max(), l.rolling(14).min()
    d["STOK"] = (100 * bol(c - ena, enu - ena)).rolling(3).mean()
    d["WR"] = -100 * bol(enu - c, enu - ena)
    r1, r2 = d.RSI.rolling(14).min(), d.RSI.rolling(14).max()
    d["SRSI"] = (100 * bol(d.RSI - r1, r2 - r1)).rolling(3).mean()
    sapma = tip.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    d["CCI"] = bol(tip - tip.rolling(20).mean(), 0.015 * sapma)
    s = c.rolling(20).std(ddof=0)
    d["BB_U"], d["BB_A"] = d.SMA20 + 2 * s, d.SMA20 - 2 * s
    e20 = ema(c, 20)
    d["KEL_U"], d["KEL_A"] = e20 + 2 * d.ATR, e20 - 2 * d.ATR

    # Hacim
    akis = tip * v
    ap = akis.where(tip.diff() > 0, 0.0).rolling(14).sum()
    an = akis.where(tip.diff() < 0, 0.0).rolling(14).sum()
    d["MFI"] = 100 * bol(ap, ap + an)
    obv = (np.sign(fark).fillna(0) * v).cumsum()
    d["OBV"], d["OBV_O"] = obv, obv.rolling(20).mean()
    d["CMF"] = bol((bol(2 * c - h - l, h - l).fillna(0) * v).rolling(20).sum(), v.rolling(20).sum())
    d["VWAP"] = bol(akis.rolling(20).sum(), v.rolling(20).sum())
    d["HACIM20"] = v.rolling(20).mean()

    # Kırılım (Donchian)
    d["DON_U"], d["DON_A"] = h.rolling(20).max().shift(), l.rolling(20).min().shift()
    return d
