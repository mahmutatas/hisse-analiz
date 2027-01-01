import logging
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

import analiz
import dogruluk
import haber
import veri

log = logging.getLogger("main")
app = FastAPI(title="Hisse Analiz")
SAYFA = Path(__file__).with_name("static") / "index.html"
test = {"durum": "yok", "biten": 0, "toplam": 0, "sonuc": None, "hata": None}
kilit = threading.Lock()


def endeks_getir():
    """BIST 100, yalnızca tamamlanmış günler. Alınamazsa None."""
    try:
        df, bilgi = veri.getir("XU100")
        return veri.kapanmis_gunler(df, bilgi["zaman"])
    except Exception as e:
        log.warning("endeks: %s", e)
        return None


def kod_duzelt(kod):
    kod = kod.strip().replace("ı", "I").replace("i", "I").replace("İ", "I").upper()
    if not re.fullmatch(r"[A-Z0-9]{3,6}", kod):
        raise HTTPException(400, "Geçersiz hisse kodu. Örnek: THYAO")
    return kod


@app.get("/", include_in_schema=False)
def sayfa():
    return FileResponse(SAYFA, headers={"Cache-Control": "no-store"})


@app.get("/api/hisse/{kod}")
def hisse(kod: str):
    kod = kod_duzelt(kod)
    try:
        df, bilgi = veri.getir(kod)
    except veri.VeriYok as e:
        raise HTTPException(502, str(e))
    olcum = test["sonuc"]
    s = analiz.analiz_et(df, veri.kapanmis_gunler(df, bilgi["zaman"]), endeks_getir(), olcum)
    benzer = None
    if olcum and s["puan"] is not None and s["piyasa_var"]:
        benzer = {ad: next((x for x in olcum[ad] if x["aralik"] == dogruluk.aralik(s["puan"])), None)
                  for ad in ("eski", "yeni")}
    return {"kod": kod, "veri": bilgi, "olcum": benzer, "vade": analiz.VADE, **s}


@app.get("/api/haber")
def piyasa_haber():
    return haber.getir()


@app.get("/api/haber/{kod}")
def hisse_haber(kod: str):
    return haber.getir(kod_duzelt(kod))


@app.get("/api/piyasa")
def piyasa():
    e = endeks_getir()
    if e is None or len(e) < 201:
        raise HTTPException(502, "BIST 100 verisi alınamadı")
    return analiz.piyasa_durumu(e)


def _test_calistir():
    try:
        endeks = endeks_getir()
        if endeks is None:
            raise RuntimeError("BIST 100 verisi alınamadı")
        kodlar, liste = veri.bist30()
        test["toplam"] = len(kodlar)
        veriler, eksik = {}, []

        def cek(kod):
            try:
                df, bilgi = veri.getir(kod)
                veriler[kod] = veri.kapanmis_gunler(df, bilgi["zaman"])
            except Exception:
                eksik.append(kod)
            with kilit:
                test["biten"] += 1

        with ThreadPoolExecutor(3) as havuz:
            list(havuz.map(cek, kodlar))
        if len(veriler) < 20:
            raise RuntimeError(f"Yalnızca {len(veriler)} hissenin verisi alınabildi, en az 20 gerekli")
        sonuc = dogruluk.olc(veriler, endeks)
        siralama = []
        for k, df in veriler.items():
            s = analiz.analiz_et(df, df, endeks)
            siralama.append({"kod": k, "puan": s["puan"], "durum": s["durum"]})
        siralama = [x for x in siralama if x["puan"] is not None]
        sonuc.update(eksik=sorted(eksik), liste=liste, zaman=time.time(),
                     siralama=sorted(siralama, key=lambda x: -x["puan"]))
        test.update(sonuc=sonuc, durum="bitti")
    except Exception as e:
        log.exception("test")
        test.update(durum="hata", hata=str(e))


@app.post("/api/test")
def test_baslat():
    with kilit:
        if test["durum"] != "calisiyor":
            test.update(durum="calisiyor", biten=0, toplam=30, hata=None)
            threading.Thread(target=_test_calistir, daemon=True).start()
    return test


@app.get("/api/test")
def test_durumu():
    return test


def yerel_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "BILGISAYARIN-IP-ADRESI"
    finally:
        s.close()


if __name__ == "__main__":
    import uvicorn
    print(f"\n  Telefonda aç (aynı Wi-Fi):  http://{yerel_ip()}:8000\n", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=8000)
