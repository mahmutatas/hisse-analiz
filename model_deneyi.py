"""Makine öğrenmesi deneyi: bilanço, kur, faiz ve teknik verilerle 10 günlük tahmin işe yarıyor mu?

Kurallar sonuç görülmeden önce sabitlendi:
- Model yalnızca o gün bilinen verileri kullanır. Bilanço, son yayın tarihi geçtikten sonra görünür.
- Yürüyen test: her altı ayda bir yalnızca geçmişle eğitilir, sonraki altı ayda sınanır.
- Eğitimle sınama arasında 10 günlük boşluk bırakılır, böylece sonuçlar eğitime sızmaz.
- Hedef: modelin en emin olduğu günlerde en az %70 isabet, normal orandan en az 5 puan fazla ve
  fark tesadüfle açıklanamayacak kadar belirgin.
"""
import json
import logging
import pickle
import sys
import time
import unicodedata
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, FunctionTransformer

import analiz
import veri
from gostergeler import hesapla

VADE, ADIM, ILK_EGITIM = 10, 126, 750      # işlem günü
EMIN = 0.90                                # en emin olunan %10
HEDEF, FARK = 70, 5
MALIYET, PORTFOY = 0.002, 5
KLASOR = Path(__file__).parent
MAKRO = {"usd": "TRY=X", "brent": "BZ=F", "sp": "^GSPC", "vix": "^VIX"}


# ---------- veri ----------
def fiyat(kod):
    import borsapy as bp
    import yfinance as yf
    for f in (lambda: yf.Ticker(kod + ".IS").history(period="10y"),
              lambda: (bp.Index(kod) if kod == "XU100" else bp.Ticker(kod)).history(period="10y")):
        for deneme in range(2):
            try:
                return veri.kapanmis_gunler(veri.temizle(f()), time.time())
            except Exception:
                time.sleep(1 + deneme)
    return None


def makro_cek():
    import borsapy as bp
    import yfinance as yf
    m = {}
    for ad, sembol in MAKRO.items():
        try:
            c = yf.Ticker(sembol).history(period="10y")["Close"].dropna()
            c.index = pd.to_datetime([t.strftime("%Y-%m-%d") for t in c.index])
            m[ad] = c[~c.index.duplicated(keep="last")]
        except Exception:
            pass
    try:
        r = bp.TCMB().history("policy")["lending"].dropna().astype(float)
        r.index = pd.to_datetime(r.index)
        if len(r):
            m["faiz"] = r[~r.index.duplicated(keep="last")].sort_index()
    except Exception:
        pass
    return {k: v for k, v in m.items() if len(v)}


def sade(s):
    s = str(s).replace("ı", "i").replace("İ", "I")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return " ".join("".join(k if k.isalnum() else " " for k in s).split())


def satir(df, kaliplar):
    adlar = [sade(x) for x in df.index]
    for tam in (True, False):
        for k in kaliplar:
            for i, a in enumerate(adlar):
                if (a == k if tam else k in a) and df.iloc[i].notna().any():
                    return pd.to_numeric(df.iloc[i], errors="coerce")
    return None


def yayin_tarihi(donem):
    """'2024Q1' -> verinin kesin yayımlanmış sayılacağı tarih. Bilerek geç tutuldu."""
    yil, c = int(donem[:4]), int(donem[-1])
    son = pd.Timestamp(yil, c * 3, 1) + pd.offsets.MonthEnd(0)
    return son + pd.Timedelta(days=135 if c == 4 else 80)


def bilanco_oranlari(gelir, bilanco):
    kar = satir(gelir, ["ana ortaklik paylari", "net donem kari zarari", "donem net kari zarari",
                        "donem kari zarari", "net donem kar", "donem net kar", "donem kari", "net kar"])
    varlik = satir(bilanco, ["toplam varliklar", "varliklar toplami", "aktif toplami", "toplam aktifler",
                             "toplam aktif", "toplam varlik"])
    oz = satir(bilanco, ["ozkaynaklar", "toplam ozkaynaklar", "ozkaynak"])
    if kar is None or varlik is None or oz is None:
        return None
    t = pd.DataFrame({"kar": kar, "varlik": varlik, "oz": oz})
    t = t[[len(str(x)) == 6 and str(x)[4] == "Q" for x in t.index]]
    t = t[t.varlik > 0].sort_index()
    ceyrek = np.array([int(x[-1]) for x in t.index])
    s = pd.DataFrame({"b_roa": t.kar * 4 / ceyrek / t.varlik, "b_ozk": t.oz / t.varlik}, index=t.index)
    onceki = [f"{int(x[:4]) - 1}{x[4:]}" for x in s.index]
    s["b_roa_fark"] = s.b_roa.values - s.b_roa.reindex(onceki).values
    s.index = [yayin_tarihi(x) for x in s.index]
    return s[~s.index.duplicated(keep="last")].sort_index() if len(s) else None


def bilanco_cek(kod):
    import borsapy as bp
    hata = ""
    for grup in ("XI_29", "UFRS"):
        try:
            t = bp.Ticker(kod)
            g = t.get_income_stmt(quarterly=True, financial_group=grup, last_n="all")
            b = t.get_balance_sheet(quarterly=True, financial_group=grup, last_n="all")
            s = bilanco_oranlari(g, b)
            if s is not None and len(s) >= 4:
                return s, ""
            hata = f"{grup}: satır eşleşmedi, örnek: {[str(x)[:25] for x in g.index[-3:]]}"
        except Exception as e:
            hata = hata or f"{type(e).__name__}"
    return None, hata


def hepsini_cek():
    dosya = KLASOR / "deney_veri.db"
    if dosya.exists() and time.time() - dosya.stat().st_mtime < 86400:
        print("Kayıtlı veri kullanılıyor.")
        return pickle.loads(dosya.read_bytes())
    kodlar, liste = veri.bist30()
    print(f"BIST 30 listesi: {liste}")
    endeks = fiyat("XU100")
    if endeks is None:
        sys.exit("BIST 100 verisi alınamadı. Biraz sonra tekrar dene.")
    with ThreadPoolExecutor(3) as h:
        f = {k: v for k, v in zip(kodlar, h.map(fiyat, kodlar)) if v is not None}
    print(f"Fiyat: {len(f)}/{len(kodlar)} hisse")
    if len(f) < 20:
        sys.exit("Yeterli hisse verisi alınamadı. Biraz sonra tekrar dene.")
    m = makro_cek()
    print(f"Makro: {', '.join(m) or 'YOK'}")
    with ThreadPoolExecutor(2) as h:
        ham = dict(zip(f, h.map(bilanco_cek, f)))
    b = {k: v for k, (v, _) in ham.items() if v is not None}
    print(f"Bilanço: {len(b)}/{len(f)} hisse")
    for k, (v, e) in list(ham.items()):
        if v is None:
            print(f"  {k}: {e}"[:110])
    paket = (f, endeks, m, b)
    if len(m) == len(MAKRO) + 1 and len(b) >= 20:
        dosya.write_bytes(pickle.dumps(paket))
    return paket


# ---------- özellikler ----------
def makro_tablo(m, gunler):
    """Yurt dışı kapanışlar BIST'ten sonra geldiği için hepsi bir gün geciktirilir."""
    t = pd.DataFrame(index=gunler)
    for ad, s in m.items():
        s = s.copy()
        s.index = s.index + pd.Timedelta(days=1)
        x = s.reindex(gunler, method="ffill")
        if ad in ("vix", "faiz"):
            t[f"m_{ad}"] = x
            t[f"m_{ad}_60"] = x - x.shift(60)
        else:
            for n in (5, 20, 60):
                t[f"m_{ad}_{n}"] = x.pct_change(n, fill_method=None)
    return t


def ozellikler(df, endeks, makro, bilanco):
    d = hesapla(df)
    c = d.Close
    e = endeks.Close.reindex(d.index, method="ffill")
    x = pd.DataFrame(index=d.index)
    for n in (5, 20, 60, 120, 250):
        x[f"g{n}"] = c.pct_change(n, fill_method=None)
    for n in (20, 60, 120):
        x[f"goreli{n}"] = x[f"g{n}"] - e.pct_change(n, fill_method=None)
    x["sma50"], x["sma200"] = c / d.SMA50 - 1, c / d.SMA200 - 1
    x["zirve"] = c / c.rolling(250).max() - 1
    x["atr"], x["macd"] = d.ATR / c, (d.MACD - d.MACD_S) / c
    x["bb"] = (c - d.SMA20) / (d.BB_U - d.SMA20).replace(0, np.nan)
    x["hacim"] = np.log((d.Volume.rolling(5).mean() + 1) / (d.Volume.rolling(60).mean() + 1))
    x["oynaklik"] = c.pct_change().rolling(20).std()
    for k in ("RSI", "ADX", "MFI", "CMF", "STOK", "AROON"):
        x[k.lower()] = d[k]
    x["puan"] = analiz.puanla(d, analiz.oylar(d, endeks))
    x["e20"], x["e60"] = e.pct_change(20, fill_method=None), e.pct_change(60, fill_method=None)
    x["e200"], x["e_oyn"] = e / e.rolling(200).mean() - 1, e.pct_change(fill_method=None).rolling(20).std()
    x = x.join(makro)
    for k in ("b_roa", "b_ozk", "b_roa_fark"):
        x[k] = bilanco[k].reindex(d.index, method="ffill") if bilanco is not None else np.nan
    return x


def tablo_kur(f, endeks, m, b):
    gunler = endeks.index
    makro = makro_tablo(m, gunler)
    ileri = lambda s: s.Close.shift(-VADE) / s.Open.shift(-1) - 1
    parca = []
    for k, df in f.items():
        df = df[df.index.isin(gunler)]
        x = ozellikler(df, endeks, makro, b.get(k))
        x["getiri"], x["endeks"] = ileri(df), ileri(endeks).reindex(df.index)
        x["kod"] = k
        parca.append(x.iloc[250:])
    t = pd.concat(parca)
    t.index.name = "gun"
    for k in ("g20", "g120", "oynaklik", "b_roa", "b_ozk"):
        t["sira_" + k] = t.groupby(level=0)[k].rank(pct=True)
    t = t.dropna(subset=["getiri", "endeks"]).replace([np.inf, -np.inf], np.nan)
    return t.reset_index().sort_values(["gun", "kod"], ignore_index=True)


# ---------- model ----------
def egit(X, y):
    lojistik = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RobustScaler(),
                             FunctionTransformer(lambda a: np.clip(a, -5, 5)), LogisticRegression(C=0.01, max_iter=2000))
    agac = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.03, max_leaf_nodes=8,
                                          min_samples_leaf=300, l2_regularization=10, random_state=0)
    modeller = [m.fit(X, y) for m in (lojistik, agac)]
    return lambda Z: np.mean([m.predict_proba(Z)[:, 1] for m in modeller], axis=0)


def yuruyen_test(t, hedef, yaz=print):
    """Her satır için, o satırı ve sonrasını hiç görmemiş modelin olasılığı ve 'emin' işareti."""
    kolon = [c for c in t.columns if c not in ("gun", "kod", "getiri", "endeks", "yukseldi", "gecti")]
    X, y = t[kolon].to_numpy(float), t[hedef].to_numpy(int)
    gunler = np.sort(t.gun.unique())
    no = np.searchsorted(gunler, t.gun.to_numpy())
    olas, emin = np.full(len(t), np.nan), np.zeros(len(t), bool)
    baslar = range(ILK_EGITIM, len(gunler), ADIM)
    for i, b in enumerate(baslar, 1):
        egitim = no < b - VADE - 1
        # Eşik, sınama dönemine bakmadan, eğitimin son bir yılında belirlenir
        ic_bas = b - VADE - 1 - 250
        ic = egit(X[no < ic_bas - VADE - 1], y[no < ic_bas - VADE - 1])
        esik = np.quantile(ic(X[(no >= ic_bas) & egitim]), EMIN)
        sina = (no >= b) & (no < b + ADIM)
        olas[sina] = egit(X[egitim], y[egitim])(X[sina])
        emin[sina] = olas[sina] >= esik
        yaz(f"  {hedef}: {i}/{len(baslar)}", end="\r")
    return olas, emin


def guven_araligi(gun, y, emin, tekrar=2000):
    """İsabet farkının %97,5 aralığı. Komşu günler benzediği için 20 günlük bloklar yeniden örneklenir."""
    blok = np.searchsorted(np.unique(gun), gun) // 20
    n = blok.max() + 1
    say = lambda w: np.bincount(blok, w, n)
    a, b, c, d = say(y * emin), say(emin * 1.0), say(y * 1.0), say(np.ones(len(y)))
    i = np.random.default_rng(0).integers(0, n, (tekrar, n))
    pay = b[i].sum(1)
    fark = a[i].sum(1)[pay > 0] / pay[pay > 0] - (c[i].sum(1) / d[i].sum(1))[pay > 0]
    return [round(100 * float(q), 1) for q in np.quantile(fark, [0.0125, 0.9875])]


def ozet(t, y, olas, emin):
    y = y.astype(float)
    if emin.sum() < 50:
        return {"n": int(emin.sum()), "normal": round(100 * y.mean(), 1)}
    return {"n": int(emin.sum()), "gun": int(t.gun[emin].nunique()), "isabet": round(100 * y[emin].mean(), 1),
            "normal": round(100 * y.mean(), 1), "aralik": guven_araligi(t.gun.to_numpy(), y, emin),
            "auc": round(float(roc_auc_score(y, olas)), 3) if 0 < y.mean() < 1 else None}


def portfoy(t, olas):
    """Her 10 günde bir modelin en beğendiği 5 hisse; karşılaştırma: tüm hisseler eşit ağırlık."""
    t = t.assign(o=olas)
    model, hepsi, endeks, once = [1.0], [1.0], [1.0], set()
    for g in np.sort(t.gun.unique())[::VADE]:
        x = t[t.gun == g]
        sec = x.nlargest(PORTFOY, "o")
        yeni = set(sec.kod)
        degisen = len(yeni - once) / len(yeni)
        once = yeni
        model.append(model[-1] * (1 + sec.getiri.mean()) * (1 - 2 * MALIYET * degisen))
        hepsi.append(hepsi[-1] * (1 + x.getiri.mean()))
        endeks.append(endeks[-1] * (1 + x.endeks.iloc[0]))
    getiri = lambda e: np.diff(e) / np.array(e[:-1])
    return {"model": round((model[-1] - 1) * 100), "hepsi": round((hepsi[-1] - 1) * 100),
            "endeks": round((endeks[-1] - 1) * 100), "donem": len(model) - 1,
            "gecen": round(100 * float((getiri(model) > getiri(hepsi)).mean()))}


def karar(s):
    def tuttu(x):
        return all("isabet" in d and d["isabet"] >= HEDEF and d["isabet"] >= d["normal"] + FARK
                   for d in (x["tum"], x["son"])) and x["tum"]["aralik"][0] > 0
    if any(tuttu(s[h]) for h in ("yukseldi", "gecti")):
        return "HEDEF TUTTU"
    g = s["gecti"]["tum"]
    if "aralik" in g and g["aralik"][0] > 0 and s["portfoy"]["model"] > s["portfoy"]["hepsi"]:
        return "HEDEF TUTMADI, zayıf bir sinyal var"
    return "HEDEF TUTMADI, işe yarar sinyal yok"


def deney(f, endeks, m, b, yaz=print):
    t = tablo_kur(f, endeks, m, b)
    t["yukseldi"], t["gecti"] = t.getiri > 0, t.getiri > t.endeks
    if t.gun.nunique() < ILK_EGITIM + ADIM:
        raise ValueError("Deney için yeterli geçmiş yok")
    s = {"satir": len(t)}
    for h in ("yukseldi", "gecti"):
        olas, emin = yuruyen_test(t, h, yaz)
        v = ~np.isnan(olas)
        z = t[v].reset_index(drop=True)
        son = (z.gun > z.gun.max() - pd.Timedelta(days=365)).to_numpy()
        s[h] = {"tum": ozet(z, z[h].to_numpy(), olas[v], emin[v]),
                "son": ozet(z[son].reset_index(drop=True), z[h].to_numpy()[son], olas[v][son], emin[v][son])}
        if h == "gecti":
            s["portfoy"] = portfoy(z, olas[v])
        s["bas"], s["bit"] = z.gun.min().strftime("%m.%Y"), z.gun.max().strftime("%m.%Y")
    s["karar"] = karar(s)
    return s


def yazdir(s):
    cizgi = "-" * 34
    print("\n" + "=" * 34 + f"\n{s['karar']}\n" + "=" * 34)
    print(f"Sınama: {s['bas']} - {s['bit']}\nModel bu dönemi önceden görmedi.")
    for h, ad in (("yukseldi", "10 günde YÜKSELİR tahmini"), ("gecti", "ENDEKSİ GEÇER tahmini")):
        print(f"{cizgi}\n{ad}")
        for k, d_ad in (("tum", "Tüm dönem"), ("son", "Son 1 yıl")):
            d = s[h][k]
            if "isabet" not in d:
                print(f" {d_ad}: emin olduğu örnek az ({d['n']})")
                continue
            print(f" {d_ad}\n  Emin olunca isabet: %{d['isabet']}\n  Normal oran:        %{d['normal']}"
                  f"\n  Fark aralığı: {d['aralik'][0]:+} / {d['aralik'][1]:+}\n  AUC: {d['auc']}  ({d['n']} tahmin, {d['gun']} gün)")
    p = s["portfoy"]
    print(f"{cizgi}\nEn iyi 5 hisse portföyü\n  Model (maliyetli): %{p['model']}\n  30 hisse eşit:     %{p['hepsi']}"
          f"\n  BIST 100:          %{p['endeks']}\n  Eşit ağırlığı geçtiği dönem: %{p['gecen']} ({p['donem']} dönem)")
    print(f"{cizgi}\nFark aralığı sıfırı içeriyorsa sonuç\ntesadüf olabilir. AUC 0.5 = yazı tura.\n"
          "Bugünkü BIST 30 listesi kullanıldı,\nsonuç olduğundan iyi görünebilir.\nYatırım tavsiyesi değildir.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    print("Veri çekiliyor, birkaç dakika sürebilir...", flush=True)
    paket = hepsini_cek()
    print("Model eğitiliyor...", flush=True)
    sonuc = deney(*paket)
    (KLASOR / "deney_sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1))
    yazdir(sonuc)
