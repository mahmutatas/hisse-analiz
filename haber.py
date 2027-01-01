"""Güncel haberler: KAP bildirimleri ve Google Haberler. Puana katılmaz, çünkü geçmişi test edilemiyor."""
import logging
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

log = logging.getLogger("haber")
TR = timezone(timedelta(hours=3))
_bellek = {}
DIKKAT = ("tedbir", "soruşturma", "dava", "ceza", "zarar", "iflas", "konkordato", "sermaye artırım", "bedelli",
          "bilanço", "finansal rapor", "temettü", "kar pay", "kâr pay", "geri alın", "brüt takas", "açığa satış",
          "faiz", "devre kesici", "birleşme", "satın al")


def _madde(baslik, url, zaman, kaynak):
    kucuk = baslik.replace("I", "ı").replace("İ", "i").lower()
    return {"baslik": baslik, "url": url if url.startswith("https://") else "", "kaynak": kaynak,
            "zaman": zaman.timestamp(), "dikkat": any(k in kucuk for k in DIKKAT)}


def google(sorgu):
    q = urllib.parse.urlencode({"q": f"{sorgu} when:7d", "hl": "tr", "gl": "TR", "ceid": "TR:tr"})
    istek = urllib.request.Request("https://news.google.com/rss/search?" + q, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(istek, timeout=10) as r:
        return ayikla(r.read(2_000_000))


def ayikla(xml):
    sonuc = []
    for x in ET.fromstring(xml).iter("item"):
        try:
            z = parsedate_to_datetime(x.findtext("pubDate"))
            sonuc.append(_madde(x.findtext("title").strip(), x.findtext("link") or "", z,
                                x.findtext("source") or "Google Haberler"))
        except (TypeError, ValueError, AttributeError):
            continue
    return sonuc


def kap(kod):
    import borsapy as bp
    t = bp.Ticker(kod).news
    if t is None or t.empty:  # kütüphane bağlantı hatasında da boş döner
        raise ValueError("KAP boş döndü")
    return [_madde(str(r.Title), str(r.URL), datetime.strptime(str(r.Date), "%d.%m.%Y %H:%M:%S").replace(tzinfo=TR), "KAP")
            for r in t.itertuples()]


def getir(kod=None):
    if kod in _bellek and time.time() - _bellek[kod][0] < 900:
        return _bellek[kod][1]
    isler = [("Google Haberler", lambda: google(f'"{kod}" hisse' if kod else '"Borsa İstanbul" OR "BIST 100"'))]
    if kod:
        isler.append(("KAP", lambda: kap(kod)))
    liste, hata = [], []
    for ad, f in isler:
        try:
            liste += f()
        except Exception as e:
            log.warning("%s: %s", ad, e)
            hata.append(ad)
    sinir = time.time() - 14 * 86400
    gorulen, temiz = set(), []
    for m in sorted(liste, key=lambda m: -m["zaman"]):
        if m["zaman"] >= sinir and m["baslik"] not in gorulen:
            gorulen.add(m["baslik"])
            temiz.append(m)
    sonuc = {"haberler": temiz[:12], "ulasilamayan": hata}
    if not hata:
        _bellek[kod] = (time.time(), sonuc)
    return sonuc
