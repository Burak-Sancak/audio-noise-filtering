import os
import numpy as np
import scipy.io.wavfile as wav
import scipy.signal as signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

ORIGINAL_DIR = "original"
NOISY_DIR    = "noisy"
FILTERED_DIR = "filtered"
PLOTS_DIR    = "plots"
GRAFIK_LIMIT = 10

os.makedirs(FILTERED_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,    exist_ok=True)


def wav_oku(yol):
    fs, veri = wav.read(yol)
    veri = veri.astype(np.float32)
    if veri.ndim == 2:
        veri = veri.mean(axis=1)
    maks = np.max(np.abs(veri))
    if maks > 0:
        veri /= maks
    return fs, veri


def wav_yaz(yol, fs, veri):
    veri_clip = np.clip(veri, -1.0, 1.0)
    wav.write(yol, fs, (veri_clip * 32767).astype(np.int16))


def snr_hesapla(temiz, islenmis):
    n = min(len(temiz), len(islenmis))
    sinyal = np.sum(temiz[:n] ** 2)
    hata   = np.sum((temiz[:n] - islenmis[:n]) ** 2) + 1e-12
    return 10.0 * np.log10(sinyal / hata)


def mse_hesapla(temiz, islenmis):
    n = min(len(temiz), len(islenmis))
    return float(np.mean((temiz[:n] - islenmis[:n]) ** 2))


def frekans_analizi(temiz, gurultulu, fs, isim, grafik_ciz=True):
    n = min(len(temiz), len(gurultulu))
    T_fft = np.abs(np.fft.rfft(temiz[:n]))
    G_fft = np.abs(np.fft.rfft(gurultulu[:n]))
    frekanslar = np.fft.rfftfreq(n, d=1.0 / fs)

    fark = np.maximum(G_fft - T_fft, 0)
    dominant_hz = frekanslar[np.argmax(fark)]

    esik = 0.20 * fark.max()
    gurultu_frekans = frekanslar[fark > esik]

    if len(gurultu_frekans) >= 2:
        bant = [float(gurultu_frekans.min()), float(gurultu_frekans.max())]
    else:
        bant = [max(20.0, dominant_hz - 500), min(dominant_hz + 500, fs / 2 * 0.95)]

    if bant[1] - bant[0] < 200:
        orta = (bant[0] + bant[1]) / 2
        bant = [max(20.0, orta - 200), min(orta + 200, fs / 2 * 0.95)]

    if grafik_ciz:
        zaman    = np.arange(n) / fs
        n_goster = min(int(fs * 0.5), n)

        fig, axler = plt.subplots(3, 1, figsize=(12, 10))
        fig.suptitle(f"Frekans Analizi — {isim}", fontsize=13, fontweight="bold")

        axler[0].plot(zaman[:n_goster], gurultulu[:n_goster], color="#e74c3c", alpha=0.7, linewidth=0.6, label="Gürültülü")
        axler[0].plot(zaman[:n_goster], temiz[:n_goster],     color="#2980b9", alpha=0.8, linewidth=0.6, label="Temiz")
        axler[0].set_xlabel("Zaman (s)")
        axler[0].set_ylabel("Genlik")
        axler[0].set_title("Dalga Formu (ilk 0.5 s)")
        axler[0].legend(fontsize=8)
        axler[0].grid(True, alpha=0.3)

        axler[1].plot(frekanslar, G_fft, color="#e74c3c", alpha=0.7, linewidth=0.8, label="Gürültülü")
        axler[1].plot(frekanslar, T_fft, color="#2980b9", alpha=0.8, linewidth=0.8, label="Temiz")
        axler[1].axvline(dominant_hz, color="#e67e22", linestyle="--", linewidth=1.2, label=f"Dom. gürültü: {dominant_hz:.0f} Hz")
        axler[1].set_xlabel("Frekans (Hz)")
        axler[1].set_ylabel("Genlik")
        axler[1].set_title("Genlik Spektrumu (FFT)")
        axler[1].legend(fontsize=8)
        axler[1].grid(True, alpha=0.3)
        axler[1].set_xlim(0, fs / 2)

        axler[2].fill_between(frekanslar, fark, color="#8e44ad", alpha=0.5, label="Gürültü farkı")
        axler[2].axhline(esik, color="#e67e22", linestyle="--", linewidth=1.0, label="Eşik (%20 maks)")
        axler[2].set_xlabel("Frekans (Hz)")
        axler[2].set_ylabel("Genlik farkı")
        axler[2].set_title("Gürültü Genlik Farkı (Gürültülü − Temiz)")
        axler[2].legend(fontsize=8)
        axler[2].grid(True, alpha=0.3)
        axler[2].set_xlim(0, fs / 2)

        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, f"{isim}_frekans_analizi.png"), dpi=150, bbox_inches="tight")
        plt.close()

    return dominant_hz, bant


def butterworth_alcak_geciren(gurultulu, fs, kesim_hz=4000.0, derece=6):
    nyquist   = fs / 2.0
    normalize = np.clip(kesim_hz / nyquist, 1e-4, 0.9999)
    sos = signal.butter(derece, normalize, btype="low", output="sos")
    return signal.sosfiltfilt(sos, gurultulu).astype(np.float32)


def butterworth_bant_durduran(gurultulu, fs, alt_hz, ust_hz, derece=4):
    nyquist = fs / 2.0
    alt_n   = np.clip(alt_hz / nyquist, 1e-4, 0.49)
    ust_n   = np.clip(ust_hz / nyquist, alt_n + 0.01, 0.9999)
    sos = signal.butter(derece, [alt_n, ust_n], btype="bandstop", output="sos")
    return signal.sosfiltfilt(sos, gurultulu).astype(np.float32)


def spektral_cikarma(gurultulu, fs, gurultu_bant, alpha=1.2, beta=0.05):
    n_fft   = 1024
    hop     = n_fft // 4
    pencere = signal.windows.hann(n_fft)

    _, _, Zxx = signal.stft(gurultulu, fs=fs, window=pencere,
                             nperseg=n_fft, noverlap=n_fft - hop)

    n_freqs    = Zxx.shape[0]
    frekanslar = np.linspace(0, fs / 2, n_freqs)
    bant_mask  = (frekanslar >= gurultu_bant[0]) & (frekanslar <= gurultu_bant[1])
    genlik     = np.abs(Zxx)

    gurultu_vektoru = np.mean(genlik, axis=1)
    if bant_mask.sum() >= 1:
        gurultu_vektoru[bant_mask] = np.mean(genlik[bant_mask, :], axis=1)

    temizlenmis = np.maximum(
        genlik - alpha * gurultu_vektoru[:, np.newaxis],
        beta * genlik
    )
    Zxx_temiz = temizlenmis * np.exp(1j * np.angle(Zxx))

    _, cikis = signal.istft(Zxx_temiz, fs=fs, window=pencere,
                             nperseg=n_fft, noverlap=n_fft - hop)
    n = len(gurultulu)
    cikis = cikis[:n] if len(cikis) >= n else np.pad(cikis, (0, n - len(cikis)))
    return cikis.astype(np.float32)


def filtrele(gurultulu_yol, temiz_yol, cikis_yol, isim, grafik_ciz=True):
    fs, temiz     = wav_oku(temiz_yol)
    _,  gurultulu = wav_oku(gurultulu_yol)

    dominant_hz, gurultu_bant = frekans_analizi(temiz, gurultulu, fs, isim, grafik_ciz)

    bd_alt = np.clip(gurultu_bant[0] * 0.9, 20.0, fs / 2.0 * 0.4)
    bd_ust = np.clip(gurultu_bant[1] * 1.1, bd_alt + 50, fs / 2.0 * 0.98)

    cikis_ag = butterworth_alcak_geciren(gurultulu, fs)
    cikis_bd = butterworth_bant_durduran(gurultulu, fs, bd_alt, bd_ust)
    cikis_sc = spektral_cikarma(gurultulu, fs, gurultu_bant)

    sonuclar = {
        "Gürültülü (başlangıç)":     {"SNR": snr_hesapla(temiz, gurultulu),  "MSE": mse_hesapla(temiz, gurultulu)},
        "Butterworth Alçak Geçiren": {"SNR": snr_hesapla(temiz, cikis_ag),   "MSE": mse_hesapla(temiz, cikis_ag)},
        "Butterworth Bant Durduran": {"SNR": snr_hesapla(temiz, cikis_bd),   "MSE": mse_hesapla(temiz, cikis_bd)},
        "Spektral Çıkarma":          {"SNR": snr_hesapla(temiz, cikis_sc),   "MSE": mse_hesapla(temiz, cikis_sc)},
    }

    filtreler = {
        "Butterworth Alçak Geçiren": cikis_ag,
        "Butterworth Bant Durduran": cikis_bd,
        "Spektral Çıkarma":          cikis_sc,
    }
    en_iyi = max(filtreler, key=lambda k: sonuclar[k]["SNR"])
    wav_yaz(cikis_yol, fs, filtreler[en_iyi])

    if grafik_ciz:
        _karsilastirma_grafigi(temiz, gurultulu, cikis_ag, cikis_bd, cikis_sc,
                               fs, isim, sonuclar)
    return sonuclar, en_iyi


def _karsilastirma_grafigi(temiz, gurultulu, ag, bd, sc, fs, isim, sonuclar):
    sinyaller = [
        ("Temiz",                      temiz,     "#2980b9"),
        ("Gürültülü",                  gurultulu, "#e74c3c"),
        ("Butterworth Alçak Geçiren",  ag,        "#27ae60"),
        ("Butterworth Bant Durduran",  bd,        "#8e44ad"),
        ("Spektral Çıkarma",           sc,        "#e67e22"),
    ]
    n_goster = min(int(fs * 0.5), len(temiz))
    zaman    = np.arange(n_goster) / fs

    fig, axler = plt.subplots(5, 2, figsize=(14, 16))
    fig.suptitle(f"Filtreleme Karşılaştırması — {isim}", fontsize=13, fontweight="bold")

    for i, (ad, sig, renk) in enumerate(sinyaller):
        axler[i, 0].plot(zaman, sig[:n_goster], color=renk, linewidth=0.6, alpha=0.85)
        baslik = ad
        if ad in sonuclar:
            baslik += f"  |  SNR={sonuclar[ad]['SNR']:.1f} dB, MSE={sonuclar[ad]['MSE']:.5f}"
        axler[i, 0].set_title(baslik, fontsize=9)
        axler[i, 0].set_ylabel("Genlik")
        axler[i, 0].grid(True, alpha=0.3)

        fft_g = np.abs(np.fft.rfft(sig))
        fft_f = np.fft.rfftfreq(len(sig), d=1.0 / fs)
        axler[i, 1].plot(fft_f, fft_g, color=renk, linewidth=0.7, alpha=0.85)
        axler[i, 1].set_title(f"{ad} — Spektrum", fontsize=9)
        axler[i, 1].set_xlabel("Frekans (Hz)")
        axler[i, 1].set_ylabel("Genlik")
        axler[i, 1].set_xlim(0, fs / 2)
        axler[i, 1].grid(True, alpha=0.3)

    axler[-1, 0].set_xlabel("Zaman (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, f"{isim}_karsilastirma.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _ozet_grafik(tum_sonuclar):
    dosyalar  = list(tum_sonuclar.keys())
    yontemler = ["Gürültülü (başlangıç)", "Butterworth Alçak Geçiren",
                 "Butterworth Bant Durduran", "Spektral Çıkarma"]
    renkler   = ["#e74c3c", "#27ae60", "#8e44ad", "#e67e22"]
    x         = np.arange(len(dosyalar))
    genislik  = 0.2

    fig, ax = plt.subplots(figsize=(max(10, len(dosyalar) * 2.5), 6))
    for i, (yontem, renk) in enumerate(zip(yontemler, renkler)):
        snrlar = [tum_sonuclar[d]["sonuclar"][yontem]["SNR"] for d in dosyalar]
        ax.bar(x + i * genislik, snrlar, genislik, label=yontem, color=renk, alpha=0.85)

    ax.set_xlabel("Ses dosyası")
    ax.set_ylabel("SNR (dB)")
    ax.set_title("Filtreleme Yöntemi Karşılaştırması — SNR (dB)")
    ax.set_xticks(x + genislik * 1.5)
    ax.set_xticklabels(dosyalar, rotation=30, ha="right", fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "ozet_snr_karsilastirma.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _ozet_istatistik(tum_sonuclar):
    yontemler = ["Gürültülü (başlangıç)", "Butterworth Alçak Geçiren",
                 "Butterworth Bant Durduran", "Spektral Çıkarma"]

    snr_baslangic, snr_ag, snr_bd, snr_sc = [], [], [], []
    mse_baslangic, mse_sc = [], []
    iyilesen = 0
    toplam   = 0

    for d in tum_sonuclar.values():
        s = d["sonuclar"]
        snr_baslangic.append(s["Gürültülü (başlangıç)"]["SNR"])
        snr_ag.append(s["Butterworth Alçak Geçiren"]["SNR"])
        snr_bd.append(s["Butterworth Bant Durduran"]["SNR"])
        snr_sc.append(s["Spektral Çıkarma"]["SNR"])
        mse_baslangic.append(s["Gürültülü (başlangıç)"]["MSE"])
        mse_sc.append(s["Spektral Çıkarma"]["MSE"])
        en_iyi_snr = max(s[k]["SNR"] for k in ["Butterworth Alçak Geçiren",
                                                 "Butterworth Bant Durduran",
                                                 "Spektral Çıkarma"])
        if en_iyi_snr > s["Gürültülü (başlangıç)"]["SNR"]:
            iyilesen += 1
        toplam += 1

    print(f"\n{'═'*60}")
    print(f"  ÖZET İSTATİSTİKLER  ({toplam} dosya)")
    print(f"{'═'*60}")
    print(f"  {'Yöntem':<35} {'Ort. SNR':>10}  {'Med. SNR':>10}")
    print(f"  {'─'*58}")
    for isim, liste in [("Gürültülü (başlangıç)", snr_baslangic),
                         ("Butterworth Alçak Geçiren", snr_ag),
                         ("Butterworth Bant Durduran", snr_bd),
                         ("Spektral Çıkarma", snr_sc)]:
        import numpy as np
        print(f"  {isim:<35} {np.mean(liste):>10.3f}  {np.median(liste):>10.3f}")
    print(f"  {'─'*58}")
    print(f"  Ortalama MSE (başlangıç) : {np.mean(mse_baslangic):.5f}")
    print(f"  Ortalama MSE (en iyi)    : {np.mean(mse_sc):.5f}")
    print(f"  {'─'*58}")
    print(f"  SNR iyileşen  : {iyilesen} / {toplam} dosya")
    print(f"  SNR kötüleşen : {toplam - iyilesen} / {toplam} dosya")
    print(f"{'═'*60}\n")


def tum_dosyalari_isle():
    temiz_dosyalar = sorted(
        [f for f in os.listdir(ORIGINAL_DIR) if f.lower().endswith(".wav")],
        key=lambda x: int(os.path.splitext(x)[0]) if os.path.splitext(x)[0].isdigit() else x
    )

    if not temiz_dosyalar:
        print("[HATA] original/ klasöründe WAV dosyası bulunamadı.")
        return

    tum_sonuclar = {}
    grafik_sayaci = 0

    for dosya in temiz_dosyalar:
        isim          = os.path.splitext(dosya)[0]
        temiz_yol     = os.path.join(ORIGINAL_DIR, dosya)
        gurultulu_yol = os.path.join(NOISY_DIR,    dosya)
        cikis_yol     = os.path.join(FILTERED_DIR, dosya)

        if not os.path.exists(gurultulu_yol):
            print(f"[ATLA] {dosya}")
            continue

        grafik_ciz = grafik_sayaci < GRAFIK_LIMIT
        print(f"\n{'─'*50}\nİşleniyor: {dosya}{' (grafik)' if grafik_ciz else ''}\n{'─'*50}")

        try:
            sonuclar, en_iyi = filtrele(gurultulu_yol, temiz_yol, cikis_yol, isim, grafik_ciz)
            tum_sonuclar[isim] = {"sonuclar": sonuclar, "en_iyi": en_iyi}
            grafik_sayaci += 1

            print(f"  {'Yöntem':<35} {'SNR (dB)':>10}  {'MSE':>12}")
            print(f"  {'─'*60}")
            for yontem, metrik in sonuclar.items():
                isaretci = " ◄ EN İYİ" if yontem == en_iyi else ""
                print(f"  {yontem:<35} {metrik['SNR']:>10.2f}  {metrik['MSE']:>12.6f}{isaretci}")

        except Exception as e:
            print(f"  [HATA] {dosya}: {e}")

    if tum_sonuclar:
        _ozet_grafik(tum_sonuclar)
        _ozet_istatistik(tum_sonuclar)

    print(f"\n{'═'*50}")
    print(f"Tamamlandı. filtered/ → ses, plots/ → grafikler")
    print(f"{'═'*50}")

if __name__ == "__main__":
    tum_dosyalari_isle()