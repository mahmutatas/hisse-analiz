"""BIST 30 genelinde ölçüm: puan şu aralıktayken 10 işlem günü sonra gerçekten ne olmuş?"""
import numpy as np
import pandas as pd

import analiz
from gostergeler import hesapla

HEDEF = 70
ARALIK = [("0-40", 0, 40), ("40-50", 40, 50), ("50-65", 50, 65), ("65-100", 65, 100.1)]


def aralik(puan):
    return next(a for a, x, y in ARALIK if x <= puan < y)


def ornekler(kapanmis, endeks):
    """Her gün için: puan, ertesi açılıştan VADE gün sonraki kapanışa getiri, aynı sürede endeks getirisi."""
    d = hesapla(kapanmis)
    p = analiz.puanla(d, analiz.oylar(d, endeks))
    ileri = lambda x: x.Close.shift(-analiz.VADE) / x.Open.shift(-1) - 1
    return pd.DataFrame({"puan": p, "getiri": ileri(kapanmis),
                         "endeks": ileri(endeks.reindex(kapanmis.index))}).dropna()


def ozet(t):
    if t.empty:
        return []
    genel = 100 * (t.getiri > 0).mean()
    genel_endeks = 100 * (t.getiri > t.endeks).mean()
    s = []
    for ad, x, y in ARALIK:
        a = t[(t.puan >= x) & (t.puan < y)]
        if len(a):
            s.append({"aralik": ad, "n": len(a), "yukselme": round(100 * (a.getiri > 0).mean(), 1),
                      "endeksi_gecme": round(100 * (a.getiri > a.endeks).mean(), 1),
                      "ort_getiri": round(100 * a.getiri.mean(), 2),
                      # 10 günlük pencereler üst üste biner; kabaca bağımsız dönem sayısı
                      "donem": int(np.ceil(a.index.nunique() / analiz.VADE)),
                      "normal": round(genel, 1), "normal_endeks": round(genel_endeks, 1)})
    return s


def olc(veriler, endeks):
    """veriler: {kod: kapanmış günler}. Son bir yıl ayrı raporlanır."""
    parca = [ornekler(df, endeks).assign(kod=k) for k, df in veriler.items()]
    t = pd.concat(parca)
    if t.empty:
        raise ValueError("ölçüm için yeterli veri yok")
    sinir = t.index.max() - pd.Timedelta(days=365)
    eski, yeni = ozet(t[t.index <= sinir]), ozet(t[t.index > sinir])
    ust = next((x for x in yeni if x["aralik"] == "65-100"), None)
    ust_eski = next((x for x in eski if x["aralik"] == "65-100"), None)
    # Hedef: iki dönemde de %70, ayrıca "her gün al" oranından en az 5 puan iyi olmalı
    tuttu = bool(ust and ust_eski and all(x["yukselme"] >= HEDEF and x["yukselme"] >= x["normal"] + 5
                                          and x["donem"] >= 10 for x in (ust, ust_eski)))
    gecen = toplam = 0
    for df in veriler.values():
        d = hesapla(df)
        b = analiz.backtest(d, analiz.puanla(d, analiz.oylar(d, endeks)))
        if b:
            toplam += 1
            gecen += b["strateji"] > b["al_bekle"]
    return {"hisse": len(veriler), "vade": analiz.VADE, "hedef": HEDEF, "hedef_tuttu": tuttu,
            "eski": eski, "yeni": yeni, "sinir": sinir.strftime("%Y-%m-%d"),
            "bekle_gecen": gecen, "bekle_toplam": toplam}
