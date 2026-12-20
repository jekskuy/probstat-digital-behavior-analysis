"""Selang kepercayaan 95% untuk skor IAT dan proporsi korban SMS/WA."""

from dataclasses import dataclass
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from scipy import stats

from .data_visualization import judul_grafik, warna_biru
from .descriptive_statistics import format_angka

TINGKAT_CI = 0.95
ALPHA_CI = 1 - TINGKAT_CI


@dataclass(frozen=True)
class Interval:
    n: int
    bawah: float
    atas: float


@dataclass(frozen=True)
class RingkasanIAT:
    skor: pd.Series
    interval_rata_rata: Interval
    mean: float
    variansi: float
    simpangan_baku: float


def interval_rata_rata_iat(data):
    """Hitung dan tampilkan selang t untuk rata-rata skor IAT."""
    iat_ci = data["skor_iat"].dropna()
    n_iat_ci = len(iat_ci)
    mean_iat_ci = iat_ci.mean()
    var_iat_ci = iat_ci.var(ddof=1)
    sd_iat_ci = iat_ci.std(ddof=1)
    df_iat_ci = n_iat_ci - 1

    se_mean_ci = sd_iat_ci / np.sqrt(n_iat_ci)
    t_kritis_ci = stats.t.ppf(1 - ALPHA_CI / 2, df_iat_ci)
    margin_mean_ci = t_kritis_ci * se_mean_ci
    bawah_mean_ci = mean_iat_ci - margin_mean_ci
    atas_mean_ci = mean_iat_ci + margin_mean_ci

    display(pd.DataFrame([{
        "n": n_iat_ci,
        "Mean IAT": mean_iat_ci,
        "SD sampel": sd_iat_ci,
        "Standard error": se_mean_ci,
        "Derajat kebebasan": df_iat_ci,
        "t kritis": t_kritis_ci,
        "Margin of error": margin_mean_ci,
        "Batas bawah": bawah_mean_ci,
        "Batas atas": atas_mean_ci,
    }]).round(6))

    display(Markdown(
        rf"$$SE_{{\bar{{x}}}} = \frac{{{sd_iat_ci:.6f}}}{{\sqrt{{{n_iat_ci}}}}} = {se_mean_ci:.6f},"
        rf"\qquad ME = {t_kritis_ci:.6f}\times {se_mean_ci:.6f} = {margin_mean_ci:.6f}.$$"
        "\n\n"
        rf"$$CI_{{95\%}}(\mu) = {mean_iat_ci:.6f} \pm {margin_mean_ci:.6f}"
        rf"= \left[{bawah_mean_ci:.6f},\ {atas_mean_ci:.6f}\right].$$"
        "\n\n"
        f"Selang estimasi rata-rata skor IAT adalah **{format_angka(bawah_mean_ci)} hingga "
        f"{format_angka(atas_mean_ci)} poin**. Dengan n besar, distribusi rata-rata sampel dapat "
        "didekati dengan distribusi normal jika observasi independen dan berasal dari mekanisme "
        "sampling yang sesuai. Skor IAT individual tetap dapat menyimpang dari normalitas."
    ))
    return RingkasanIAT(iat_ci, Interval(n_iat_ci, bawah_mean_ci, atas_mean_ci), mean_iat_ci, var_iat_ci, sd_iat_ci)


def interval_proporsi_korban(data):
    """Hitung dan tampilkan selang z untuk proporsi korban."""
    korban_ci = data["korban"].dropna()
    n_status_ci = len(korban_ci)
    x_korban_ci = int(korban_ci.eq(1).sum())
    x_bukan_ci = int(korban_ci.eq(0).sum())
    p_korban_ci = x_korban_ci / n_status_ci
    cukup_normal_ci = min(x_korban_ci, x_bukan_ci) >= 10

    z_kritis_ci = stats.norm.ppf(1 - ALPHA_CI / 2)
    se_proporsi_ci = np.sqrt(p_korban_ci * (1 - p_korban_ci) / n_status_ci)
    margin_proporsi_ci = z_kritis_ci * se_proporsi_ci
    bawah_proporsi_ci = p_korban_ci - margin_proporsi_ci
    atas_proporsi_ci = p_korban_ci + margin_proporsi_ci

    display(pd.DataFrame([{
        "n status valid": n_status_ci,
        "Korban": x_korban_ci,
        "Bukan korban": x_bukan_ci,
        "Kecukupan normal": "Terpenuhi" if cukup_normal_ci else "Tidak terpenuhi",
        "Proporsi sampel": p_korban_ci,
        "Standard error": se_proporsi_ci,
        "z kritis": z_kritis_ci,
        "Margin of error": margin_proporsi_ci,
        "Batas bawah": bawah_proporsi_ci,
        "Batas atas": atas_proporsi_ci,
    }]).round(6))

    display(Markdown(
        rf"$$\hat p=\frac{{{x_korban_ci}}}{{{n_status_ci}}}={p_korban_ci:.6f},\qquad "
        rf"SE_{{\hat p}}=\sqrt{{\frac{{{p_korban_ci:.6f}(1-{p_korban_ci:.6f})}}{{{n_status_ci}}}}}"
        rf"={se_proporsi_ci:.6f}.$$"
        "\n\n"
        rf"$$CI_{{95\%}}(p)={p_korban_ci:.6f}\pm {z_kritis_ci:.6f}\times {se_proporsi_ci:.6f}"
        rf"=\left[{bawah_proporsi_ci:.6f},\ {atas_proporsi_ci:.6f}\right].$$"
        "\n\n"
        f"Jumlah korban (**{format_angka(x_korban_ci, 0)}**) dan bukan korban "
        f"(**{format_angka(x_bukan_ci, 0)}**) sama-sama melampaui ambang 10. Dengan pendekatan z, "
        f"selang estimasi proporsi korban adalah **{format_angka(100 * bawah_proporsi_ci)}% "
        f"hingga {format_angka(100 * atas_proporsi_ci)}%**. Estimasi ini memakai status valid. "
        "Status yang tidak diketahui dikeluarkan dari penyebut."
    ))
    return Interval(n_status_ci, bawah_proporsi_ci, atas_proporsi_ci)


def periksa_normalitas_iat(ringkasan):
    """Tampilkan ukuran bentuk distribusi dan Q–Q plot skor IAT."""
    iat_ci = ringkasan.skor
    n_iat_ci = len(iat_ci)
    mean_iat_ci, sd_iat_ci = ringkasan.mean, ringkasan.simpangan_baku

    skew_iat_ci = iat_ci.skew()
    kurtosis_iat_ci = iat_ci.kurt()
    quantil_amatan_ci = iat_ci.quantile([0.01, 0.99]).to_numpy()
    quantil_normal_ci = stats.norm.ppf([0.01, 0.99], loc=mean_iat_ci, scale=sd_iat_ci)

    display(pd.DataFrame([{
        "n": n_iat_ci,
        "Mean": mean_iat_ci,
        "Median": iat_ci.median(),
        "Minimum": iat_ci.min(),
        "Maksimum": iat_ci.max(),
        "Skewness": skew_iat_ci,
        "Excess kurtosis": kurtosis_iat_ci,
    }]).round(4))
    display(pd.DataFrame({
        "Kuantil": ["1%", "99%"],
        "Skor IAT": quantil_amatan_ci,
        "Normal dengan mean dan SD sampel": quantil_normal_ci,
    }).set_index("Kuantil").round(2))

    (qq_teoretis_ci, qq_amatan_ci), (qq_slope_ci, qq_intercept_ci, _) = stats.probplot(iat_ci, dist="norm")

    fig, ax = plt.subplots(figsize=(8.2, 4.9), layout="constrained")
    ax.scatter(qq_teoretis_ci, qq_amatan_ci, s=13, alpha=0.56, color=warna_biru, linewidths=0, label="Skor IAT")
    ax.plot(
        qq_teoretis_ci, qq_intercept_ci + qq_slope_ci * qq_teoretis_ci, "--",
        color="#A34B31", linewidth=1.7, label="Garis acuan normal",
    )
    judul_grafik(ax, "Q–Q plot normal skor total IAT", n_iat_ci)
    ax.set(xlabel="Kuantil teoretis normal baku", ylabel="Kuantil skor IAT teramati")
    ax.legend(loc="upper left", frameon=True)
    plt.show()

    display(Markdown(
        "Titik menyimpang secara sistematis dari garis acuan di bagian ekor. Skor dibatasi pada 0–100 "
        f"dan condong ke kanan (skewness **{format_angka(skew_iat_ci, 3)}**, excess kurtosis "
        f"**{format_angka(kurtosis_iat_ci, 3)}**). Pada persentil ke-1, skor teramati "
        f"**{format_angka(quantil_amatan_ci[0])}** dibanding **{format_angka(quantil_normal_ci[0])}** "
        "pada kurva normal pembanding. Pemeriksaan ini tidak mendukung asumsi normalitas yang dibutuhkan "
        "untuk mengandalkan cakupan nominal interval chi-square."
    ))


def interval_variansi_iat(ringkasan):
    """Hitung selang chi-square klasik dan tampilkan catatan asumsi."""
    n_iat_ci = len(ringkasan.skor)
    df_iat_ci, var_iat_ci = n_iat_ci - 1, ringkasan.variansi

    chi2_bawah_ci = stats.chi2.ppf(ALPHA_CI / 2, df_iat_ci)
    chi2_atas_ci = stats.chi2.ppf(1 - ALPHA_CI / 2, df_iat_ci)
    bawah_var_ci = df_iat_ci * var_iat_ci / chi2_atas_ci
    atas_var_ci = df_iat_ci * var_iat_ci / chi2_bawah_ci

    display(pd.DataFrame([{
        "n": n_iat_ci,
        "Variansi sampel (poin²)": var_iat_ci,
        "Derajat kebebasan": df_iat_ci,
        "χ² kuantil 0,025": chi2_bawah_ci,
        "χ² kuantil 0,975": chi2_atas_ci,
        "Batas bawah (poin²)": bawah_var_ci,
        "Batas atas (poin²)": atas_var_ci,
    }]).round(6))

    display(Markdown(
        rf"$$CI_{{95\%}}(\sigma^2)=\left["
        rf"\frac{{{df_iat_ci}\times {var_iat_ci:.6f}}}{{{chi2_atas_ci:.6f}}},\ "
        rf"\frac{{{df_iat_ci}\times {var_iat_ci:.6f}}}{{{chi2_bawah_ci:.6f}}}"
        rf"\right]=\left[{bawah_var_ci:.6f},\ {atas_var_ci:.6f}\right].$$"
        "\n\n"
        f"Perhitungan klasik menghasilkan **{format_angka(bawah_var_ci)} hingga "
        f"{format_angka(atas_var_ci)} poin²**. Interval ini ditampilkan sebagai contoh perhitungan. "
        "**Cakupan 95% tidak dapat diandalkan** untuk distribusi skor IAT yang diamati "
        "karena pemeriksaan normalitas menunjukkan penyimpangan."
    ))
    return Interval(n_iat_ci, bawah_var_ci, atas_var_ci)


def tampilkan_bootstrap_dan_ringkasan(ringkasan, proporsi, variansi):
    """Jalankan bootstrap persentil dan tampilkan seluruh interval."""
    iat_ci = ringkasan.skor
    rata_rata = ringkasan.interval_rata_rata

    bootstrap_var_ci = stats.bootstrap(
        (iat_ci.to_numpy(),),
        partial(np.var, ddof=1),
        confidence_level=TINGKAT_CI,
        method="percentile",
        n_resamples=10_000,
        batch=250,
        vectorized=True,
        rng=np.random.default_rng(2026),
    )
    bawah_boot_ci = bootstrap_var_ci.confidence_interval.low
    atas_boot_ci = bootstrap_var_ci.confidence_interval.high

    display(Markdown(
        f"Selang bootstrap persentil 95% untuk variansi IAT adalah **{format_angka(bawah_boot_ci)} "
        f"hingga {format_angka(atas_boot_ci)} poin²**. Gunakan sebagai pembanding yang tidak "
        "mengandalkan normalitas skor, dengan mempertimbangkan keterbatasan desain survei."
    ))

    ringkasan_ci = pd.DataFrame(
        [
            ("Rata-rata IAT", "t-Student", rata_rata.n, rata_rata.bawah, rata_rata.atas, "poin"),
            ("Proporsi korban SMS/WA", "Normal (z)", proporsi.n, 100 * proporsi.bawah, 100 * proporsi.atas, "%"),
            ("Variansi IAT", "Chi-square (contoh klasik)", variansi.n, variansi.bawah, variansi.atas, "poin²"),
            ("Variansi IAT", "Bootstrap persentil", len(iat_ci), bawah_boot_ci, atas_boot_ci, "poin²"),
        ],
        columns=["Parameter", "Metode", "n valid", "Batas bawah", "Batas atas", "Satuan"],
    )
    display(ringkasan_ci.round(2))
    return ringkasan_ci
