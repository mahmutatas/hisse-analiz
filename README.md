# Hisse Analiz

BIST hisseleri için günlük teknik analiz sunucusu ve mobil test ekranı.

## Çalıştırma

Python 3.11 veya üzeri gerekir.

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # Mac / Linux
    pip install -r requirements.txt
    python main.py

Terminalde yazan `http://192.168...:8000` adresini telefonda aç. Telefon ve bilgisayar aynı Wi-Fi'da olmalı.

Açılmazsa Windows Güvenlik Duvarı'nda Python'a "özel ağ" izni ver. Sunucuyu yalnızca güvendiğin ağda çalıştır, giriş ekranı yok.

Veri kaynaklarına bağlanmadan denemek için `ORNEK_VERI=1` ortam değişkenini ayarla. O modda fiyatlar uydurmadır.

## Ekranlar

- **Hisse:** puan, giriş koşulları, grafik, 29 gösterge, seviyeler, geri test, KAP ve Google Haberler
- **Piyasa:** BIST 100'ün durumu ve genel haberler
- **Test:** puanın BIST 30'da son 5 yılda ne kadar tuttuğu, %70 hedefiyle karşılaştırma

## Dosyalar

- `veri.py` fiyat kaynakları ve önbellek
- `gostergeler.py` gösterge hesapları
- `analiz.py` puan, ağırlıklar, geri test, giriş koşulları
- `dogruluk.py` BIST 30 doğruluk ölçümü
- `haber.py` haberler
- `model_deneyi.py` makine öğrenmesi deneyi: `pip install scikit-learn`, sonra `python model_deneyi.py`
- `test_uygulama.py` testler (`pip install pytest httpx`, sonra `pytest`)

API dokümantasyonu: `/docs`

## Sınırlar

- yfinance ve borsapy resmi borsa API'si değildir. Veri gecikebilir veya kesilebilir.
- Puan yükselme olasılığı değildir. Ağırlıklar elle seçildi, optimize edilmedi.
- Haberler puana katılmaz, çünkü geçmiş etkileri test edilmedi.
- Test bugünkü BIST 30 listesiyle yapılır, bu yüzden sonuç olduğundan iyi görünebilir.
- Geçmiş sonuç gelecekteki kazancı göstermez. Yatırım tavsiyesi değildir.
