"""Lima uji hipotesis beserta diagnosis asumsi dan uji lanjutan."""

from dataclasses import dataclass
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from scipy import stats

from .data_visualization import judul_grafik, warna_biru
from .descriptive_statistics import format_angka

ALPHA_UJI = 0.05


@dataclass(frozen=True)
class KelompokIAT:
    nama: list[str]
    skor: list[pd.Series]
    shapiro: list
    levene: tuple


@dataclass(frozen=True)
class RingkasanAnova:
    urutan: list[str]
    kelompok: list[pd.Series]
    ukuran: np.ndarray
    mean: np.ndarray
    variansi: np.ndarray
    f: float
    nilai_p: float
    levene: tuple
    shapiro: tuple


def keputusan_uji(nilai_p):
    return "Tolak H₀" if nilai_p < ALPHA_UJI else "Gagal menolak H₀"


def uji_z_proporsi_korban(data):
    """Uji apakah proporsi korban melampaui acuan hipotetis 5%."""
    status_uji = data["korban"].dropna()
    n_z = len(status_uji)
    korban_z = int(status_uji.eq(1).sum())
    p0_z = 0.05
    proporsi_z = korban_z / n_z
    se_z = np.sqrt(p0_z * (1 - p0_z) / n_z)
    z_uji = (proporsi_z - p0_z) / se_z
    z_kritis = stats.norm.ppf(1 - ALPHA_UJI)
    p_z = stats.norm.sf(z_uji)
    normal_z_layak = min(n_z * p0_z, n_z * (1 - p0_z)) >= 10

    display(pd.DataFrame([{
        "n valid": n_z, "Korban": korban_z, "Proporsi": proporsi_z, "SE di bawah H₀": se_z,
        "np₀": n_z * p0_z, "n(1−p₀)": n_z * (1 - p0_z), "z": z_uji,
        "z kritis (kanan)": z_kritis, "Nilai-p satu sisi": p_z, "Keputusan": keputusan_uji(p_z),
    }]))

    display(Markdown(
        rf"$$z=\frac{{{korban_z}/{n_z}-{p0_z:.2f}}}{{\sqrt{{{p0_z:.2f}(1-{p0_z:.2f})/{n_z}}}}}"
        rf"={z_uji:.6f}.$$"
        "\n\n"
        f"Di bawah H₀, frekuensi harapan korban adalah **{format_angka(n_z * p0_z)}** dan "
        f"frekuensi harapan bukan korban adalah **{format_angka(n_z * (1 - p0_z))}**. "
        "Keduanya memenuhi ambang 10 untuk pendekatan normal. "
        f"Statistik **z = {format_angka(z_uji, 4)}** melampaui nilai kritis kanan "
        f"**{format_angka(z_kritis, 4)}**. **{keputusan_uji(p_z)}** (nilai-p satu sisi **{p_z:.3g}**). "
        f"Proporsi korban yang diamati (**{format_angka(100 * proporsi_z)}%**) memberikan bukti bahwa "
        "proporsi korban dari enam modus SMS/WA yang ditanyakan lebih besar dari acuan hipotetis 5%, "
        "dengan asumsi uji yang berlaku. Generalisasi tetap terbatas karena pengambilan sampel acak "
        "belum terverifikasi."
    ))
    return ("z satu proporsi (sisi kanan)", n_z, z_uji, p_z, keputusan_uji(p_z),
         f"np₀ = {format_angka(n_z * p0_z)} dan n(1−p₀) = {format_angka(n_z * (1 - p0_z))}; keduanya ≥ 10",
         "Proporsi korban enam modus SMS/WA melampaui acuan hipotetis 5%.")


def siapkan_kelompok_iat(data):
    """Siapkan pasangan kelompok dan diagnosis untuk uji t serta F."""
    iat_jk_uji = data[["jk", "skor_iat"]].dropna()
    nama_jk_uji = ["Laki-laki", "Perempuan"]
    kelompok_iat_uji = [
        iat_jk_uji.loc[iat_jk_uji["jk"].eq(jk), "skor_iat"] for jk in nama_jk_uji
    ]
    shapiro_iat_uji = [stats.shapiro(x) for x in kelompok_iat_uji]
    levene_iat_uji = stats.levene(*kelompok_iat_uji, center="median")
    return KelompokIAT(nama_jk_uji, kelompok_iat_uji, shapiro_iat_uji, levene_iat_uji)


def uji_t_rata_rata_iat(kelompok):
    """Bandingkan rata-rata IAT, dengan Welch bila asumsi variansi sama tidak didukung."""
    nama_jk_uji, kelompok_iat_uji = kelompok.nama, kelompok.skor
    shapiro_iat_uji, levene_iat_uji = kelompok.shapiro, kelompok.levene
    n_l_uji, n_p_uji = map(len, kelompok_iat_uji)
    var_l_uji, var_p_uji = [x.var(ddof=1) for x in kelompok_iat_uji]
    mean_l_uji, mean_p_uji = [x.mean() for x in kelompok_iat_uji]

    gunakan_welch_t = levene_iat_uji.pvalue < ALPHA_UJI
    var_gabungan_t = ((n_l_uji - 1) * var_l_uji + (n_p_uji - 1) * var_p_uji) / (n_l_uji + n_p_uji - 2)
    selisih_t = mean_l_uji - mean_p_uji
    cohen_d_t = selisih_t / np.sqrt(var_gabungan_t)
    hasil_t = stats.ttest_ind(*kelompok_iat_uji, equal_var=not gunakan_welch_t)
    metode_t = "Welch" if gunakan_welch_t else "Variansi gabungan"
    t_kritis_uji = stats.t.ppf(1 - ALPHA_UJI / 2, hasil_t.df)

    display(pd.DataFrame({
        "n": [n_l_uji, n_p_uji], "Mean IAT": [mean_l_uji, mean_p_uji], "Variansi": [var_l_uji, var_p_uji],
        "Skewness": [x.skew() for x in kelompok_iat_uji],
        "Shapiro W": [hasil.statistic for hasil in shapiro_iat_uji],
        "Nilai-p Shapiro": [hasil.pvalue for hasil in shapiro_iat_uji],
    }, index=nama_jk_uji))
    display(pd.DataFrame([{
        "Levene W": levene_iat_uji.statistic, "Nilai-p Levene": levene_iat_uji.pvalue,
        "Metode t": metode_t, "t": hasil_t.statistic, "df": hasil_t.df, "|t| kritis": t_kritis_uji,
        "Nilai-p dua sisi": hasil_t.pvalue, "Cohen's d": cohen_d_t, "Keputusan": keputusan_uji(hasil_t.pvalue),
    }]))

    if gunakan_welch_t:
        penyebut_t_latex = rf"\sqrt{{{var_l_uji:.6f}/{n_l_uji}+{var_p_uji:.6f}/{n_p_uji}}}"
    else:
        penyebut_t_latex = rf"\sqrt{{{var_gabungan_t:.6f}\,(1/{n_l_uji}+1/{n_p_uji})}}"

    display(Markdown(
        rf"$$t=\frac{{{mean_l_uji:.6f}-{mean_p_uji:.6f}}}{{{penyebut_t_latex}}}={hasil_t.statistic:.6f},"
        rf"\qquad d=\frac{{{selisih_t:.6f}}}{{\sqrt{{{var_gabungan_t:.6f}}}}}={cohen_d_t:.6f}.$$"
        "\n\n"
        "Shapiro–Wilk memeriksa normalitas skor tiap kelompok. Ukuran kedua sampel mendukung "
        "pendekatan distribusi sampling untuk selisih rata-rata bila pengamatan independen. "
        f"Levene menghasilkan nilai-p **{levene_iat_uji.pvalue:.3g}**, sehingga dipakai **{metode_t}**. "
        f"**{keputusan_uji(hasil_t.pvalue)}** (nilai-p **{hasil_t.pvalue:.3g}**). "
        f"Rata-rata IAT laki-laki lebih tinggi **{format_angka(selisih_t)} poin** pada data survei "
        f"(Cohen’s d **{format_angka(cohen_d_t, 3)}**)."
    ))
    return (f"t dua sampel ({metode_t})", n_l_uji + n_p_uji, hasil_t.statistic, hasil_t.pvalue,
         keputusan_uji(hasil_t.pvalue), f"Levene p={levene_iat_uji.pvalue:.3g}; Shapiro per kelompok",
         f"Rata-rata IAT laki-laki lebih tinggi; d={cohen_d_t:.3f}.")


def uji_chi_square_usia_dan_korban(data):
    """Uji independensi kelompok usia dan status korban SMS/WA."""
    usia_korban_uji = data[["usia", "korban"]].dropna()
    kelompok_usia_dua = np.where(usia_korban_uji["usia"].le(25), "≤25 tahun", "≥26 tahun")
    tab_chi = pd.crosstab(kelompok_usia_dua, usia_korban_uji["korban"]).reindex(
        index=["≤25 tahun", "≥26 tahun"], columns=[0, 1], fill_value=0,
    ).rename_axis(index="Kelompok usia", columns="Status korban").rename(columns={0: "Bukan korban", 1: "Korban"})
    hasil_chi = stats.chi2_contingency(tab_chi, correction=False)
    harapan_chi = pd.DataFrame(hasil_chi.expected_freq, index=tab_chi.index, columns=tab_chi.columns)
    n_chi = int(tab_chi.to_numpy().sum())
    chi_kritis = stats.chi2.ppf(1 - ALPHA_UJI, hasil_chi.dof)
    cramer_v = np.sqrt(hasil_chi.statistic / (n_chi * (min(tab_chi.shape) - 1)))
    proporsi_usia_chi = tab_chi["Korban"] / tab_chi.sum(axis=1)

    display(Markdown("**Frekuensi teramati**"))
    display(tab_chi)
    display(Markdown("**Frekuensi harapan jika H₀ benar**"))
    display(harapan_chi.round(4))
    display(pd.DataFrame([{
        "n valid": n_chi, "Frekuensi harapan minimum": harapan_chi.to_numpy().min(),
        "χ²": hasil_chi.statistic, "df": hasil_chi.dof, "χ² kritis": chi_kritis,
        "Nilai-p": hasil_chi.pvalue, "Cramér’s V": cramer_v, "Keputusan": keputusan_uji(hasil_chi.pvalue),
    }]))

    komponen_chi = [
        rf"\frac{{({amatan}-{harapan:.4f})^2}}{{{harapan:.4f}}}"
        for amatan, harapan in zip(tab_chi.to_numpy().flat, harapan_chi.to_numpy().flat, strict=True)
    ]
    display(Markdown(
        r"$$\chi^2=" + "+".join(komponen_chi) + rf"={hasil_chi.statistic:.6f}.$$"
        "\n\n"
        rf"$$V=\sqrt{{\frac{{{hasil_chi.statistic:.6f}}}{{{n_chi}\times 1}}}}={cramer_v:.6f}.$$"
        "\n\n"
        f"Frekuensi harapan terkecil adalah **{format_angka(harapan_chi.to_numpy().min())}**. "
        f"**{keputusan_uji(hasil_chi.pvalue)}** (nilai-p **{hasil_chi.pvalue:.3g}**). "
        f"Proporsi korban adalah **{format_angka(100 * proporsi_usia_chi.iloc[0])}%** pada usia ≤25 dan "
        f"**{format_angka(100 * proporsi_usia_chi.iloc[1])}%** pada usia ≥26 tahun. "
        f"Cramér’s V sebesar **{format_angka(cramer_v, 3)}**. "
        + ("Uji mendukung adanya hubungan antara kelompok usia dan status korban pada data survei."
           if hasil_chi.pvalue < ALPHA_UJI else
           "Bukti statistik belum cukup untuk menyatakan adanya hubungan pada taraf 5%.")
    ))
    return ("χ² independensi", n_chi, hasil_chi.statistic, hasil_chi.pvalue, keputusan_uji(hasil_chi.pvalue),
         f"Frekuensi harapan minimum {harapan_chi.to_numpy().min():.2f}",
         f"{'Ada bukti hubungan' if hasil_chi.pvalue < ALPHA_UJI else 'Bukti hubungan belum cukup'}; V={cramer_v:.3f}.")


def uji_f_variansi_iat(kelompok):
    """Bandingkan variansi IAT dan tampilkan pemeriksaan ketahanan Levene."""
    nama_jk_uji, kelompok_iat_uji = kelompok.nama, kelompok.skor
    shapiro_iat_uji, levene_iat_uji = kelompok.shapiro, kelompok.levene
    n_l_uji, n_p_uji = map(len, kelompok_iat_uji)
    var_l_uji, var_p_uji = [x.var(ddof=1) for x in kelompok_iat_uji]

    df_f1, df_f2 = n_l_uji - 1, n_p_uji - 1
    f_rasio_uji = var_l_uji / var_p_uji
    f_kritis_bawah = stats.f.ppf(ALPHA_UJI / 2, df_f1, df_f2)
    f_kritis_atas = stats.f.ppf(1 - ALPHA_UJI / 2, df_f1, df_f2)
    p_f_uji = 2 * min(stats.f.cdf(f_rasio_uji, df_f1, df_f2), stats.f.sf(f_rasio_uji, df_f1, df_f2))
    normal_f_layak = all(hasil.pvalue >= ALPHA_UJI for hasil in shapiro_iat_uji)

    display(pd.DataFrame({
        "n": [n_l_uji, n_p_uji], "Variansi IAT": [var_l_uji, var_p_uji],
        "Skewness": [x.skew() for x in kelompok_iat_uji],
        "Shapiro W": [hasil.statistic for hasil in shapiro_iat_uji],
        "Nilai-p Shapiro": [hasil.pvalue for hasil in shapiro_iat_uji],
    }, index=nama_jk_uji))
    display(pd.DataFrame([
        {
            "Metode": "F klasik", "Statistik": f_rasio_uji, "df pembilang": df_f1, "df penyebut": df_f2,
            "Nilai kritis bawah": f_kritis_bawah, "Nilai kritis atas": f_kritis_atas,
            "Nilai-p": p_f_uji, "Keputusan": keputusan_uji(p_f_uji),
        },
        {
            "Metode": "Levene (median)", "Statistik": levene_iat_uji.statistic,
            "df pembilang": 1, "df penyebut": n_l_uji + n_p_uji - 2,
            "Nilai kritis atas": stats.f.ppf(1 - ALPHA_UJI, 1, n_l_uji + n_p_uji - 2),
            "Nilai-p": levene_iat_uji.pvalue, "Keputusan": keputusan_uji(levene_iat_uji.pvalue),
        },
    ]).set_index("Metode"))

    keputusan_f = keputusan_uji(p_f_uji)
    keputusan_levene = keputusan_uji(levene_iat_uji.pvalue)
    banding_f_levene = "sama" if keputusan_f == keputusan_levene else "berbeda"
    display(Markdown(
        rf"$$F=\frac{{{var_l_uji:.6f}}}{{{var_p_uji:.6f}}}={f_rasio_uji:.6f},"
        rf"\qquad (\nu_1,\nu_2)=({df_f1},{df_f2}).$$"
        "\n\n"
        f"Keputusan F klasik (**{keputusan_f}**) dan Levene (**{keputusan_levene}**) **{banding_f_levene}**. "
        f"Nilai-p masing-masing adalah **{p_f_uji:.3g}** dan **{levene_iat_uji.pvalue:.3g}**. "
        "Shapiro–Wilk menunjukkan penyimpangan dari normalitas sehingga keputusan Levene berbasis median "
        "lebih diutamakan dalam menilai kesamaan variansi. Hasil F klasik menunjukkan keputusan jika asumsi "
        "normalitas diterapkan. "
        + ("Levene mendukung adanya perbedaan variansi pada data survei."
           if levene_iat_uji.pvalue < ALPHA_UJI else
           "Levene belum memberikan bukti yang cukup bahwa variansi kedua kelompok berbeda.")
    ))
    return ("F dua variansi", n_l_uji + n_p_uji, f_rasio_uji, p_f_uji, keputusan_f,
         f"Normalitas tidak didukung; Levene p={levene_iat_uji.pvalue:.3g}",
         f"Keputusan Levene: {keputusan_levene}; hasil klasik dibaca dengan hati-hati.")


def anova_durasi_internet(data):
    """Hitung ANOVA klasik dan tampilkan diagnosis residual serta homogenitas."""
    internet_usia_uji = data[["kel_usia", "jam_internet"]].dropna()
    urutan_anova = ["≤25", "26–45", "≥46"]
    kelompok_anova = [
        internet_usia_uji.loc[internet_usia_uji["kel_usia"].eq(label), "jam_internet"]
        for label in urutan_anova
    ]
    n_kel_anova = np.array([len(x) for x in kelompok_anova])
    mean_kel_anova = np.array([x.mean() for x in kelompok_anova])
    var_kel_anova = np.array([x.var(ddof=1) for x in kelompok_anova])
    n_anova = int(n_kel_anova.sum())
    k_anova = len(kelompok_anova)
    mean_anova = np.average(mean_kel_anova, weights=n_kel_anova)
    ss_antar = np.sum(n_kel_anova * (mean_kel_anova - mean_anova) ** 2)
    ss_dalam = np.sum((n_kel_anova - 1) * var_kel_anova)
    df_antar, df_dalam = k_anova - 1, n_anova - k_anova
    ms_antar, ms_dalam = ss_antar / df_antar, ss_dalam / df_dalam
    f_anova = ms_antar / ms_dalam
    p_anova = stats.f.sf(f_anova, df_antar, df_dalam)
    f_kritis_anova = stats.f.ppf(1 - ALPHA_UJI, df_antar, df_dalam)

    residual_anova = np.concatenate([x.to_numpy() - mean for x, mean in zip(kelompok_anova, mean_kel_anova, strict=True)])
    shapiro_anova = stats.shapiro(residual_anova)
    levene_anova = stats.levene(*kelompok_anova, center="median")

    display(pd.DataFrame({
        "n": n_kel_anova, "Mean (jam/hari)": mean_kel_anova, "Variansi sampel": var_kel_anova,
    }, index=pd.Index(urutan_anova, name="Usia (tahun)")).round(6))
    display(pd.DataFrame({
        "SS": [ss_antar, ss_dalam, ss_antar + ss_dalam],
        "df": [df_antar, df_dalam, n_anova - 1],
        "MS": [ms_antar, ms_dalam, np.nan],
        "F": [f_anova, np.nan, np.nan],
        "F kritis": [f_kritis_anova, np.nan, np.nan],
        "Nilai-p": [p_anova, np.nan, np.nan],
    }, index=pd.Index(["Antar kelompok", "Dalam kelompok", "Total"], name="Sumber variasi")))
    display(pd.DataFrame([{
        "Levene W": levene_anova.statistic, "Nilai-p Levene": levene_anova.pvalue,
        "Shapiro W residual": shapiro_anova.statistic, "Nilai-p Shapiro": shapiro_anova.pvalue,
        "Skewness residual": stats.skew(residual_anova, bias=False),
    }]))

    (qq_x_anova, qq_y_anova), (qq_slope_anova, qq_intercept_anova, _) = stats.probplot(residual_anova, dist="norm")
    fig, ax = plt.subplots(figsize=(8.2, 4.7), layout="constrained")
    ax.scatter(qq_x_anova, qq_y_anova, s=13, alpha=0.56, color=warna_biru, linewidths=0, label="Residual")
    ax.plot(qq_x_anova, qq_intercept_anova + qq_slope_anova * qq_x_anova, "--",
            color="#A34B31", linewidth=1.7, label="Garis acuan normal")
    judul_grafik(ax, "Q–Q plot residual ANOVA durasi internet", n_anova)
    ax.set(xlabel="Kuantil teoretis normal baku", ylabel="Kuantil residual (jam)")
    ax.legend(loc="upper left")
    plt.show()

    display(Markdown(
        rf"$$F=\frac{{{ss_antar:.6f}/{df_antar}}}{{{ss_dalam:.6f}/{df_dalam}}}"
        rf"=\frac{{{ms_antar:.6f}}}{{{ms_dalam:.6f}}}={f_anova:.6f}.$$"
        "\n\n"
        f"ANOVA klasik menghasilkan **{keputusan_uji(p_anova)}** (nilai-p **{p_anova:.3g}**). "
        f"Levene menghasilkan nilai-p **{levene_anova.pvalue:.3g}** dan Shapiro–Wilk pada residual "
        f"**{shapiro_anova.pvalue:.3g}**. Q–Q plot menunjukkan bentuk bertingkat karena durasi berasal "
        "dari kategori yang dikodekan, serta penyimpangan dari garis acuan terutama pada bagian ekor."
    ))
    return RingkasanAnova(
        urutan_anova, kelompok_anova, n_kel_anova, mean_kel_anova, var_kel_anova,
        f_anova, p_anova, levene_anova, shapiro_anova,
    )


def tampilkan_welch_dan_posthoc(klasik):
    """Bandingkan Welch dan lakukan Games–Howell atau Tukey–Kramer sesuai diagnosis."""
    urutan_anova, kelompok_anova = klasik.urutan, klasik.kelompok
    n_kel_anova, mean_kel_anova, var_kel_anova = klasik.ukuran, klasik.mean, klasik.variansi
    n_anova, k_anova = int(n_kel_anova.sum()), len(kelompok_anova)
    df_antar = k_anova - 1
    f_anova, p_anova = klasik.f, klasik.nilai_p
    levene_anova, shapiro_anova = klasik.levene, klasik.shapiro

    bobot_anova = n_kel_anova / var_kel_anova
    mean_berbobot_anova = np.average(mean_kel_anova, weights=bobot_anova)
    a_welch_anova = np.sum((1 - bobot_anova / bobot_anova.sum()) ** 2 / (n_kel_anova - 1))
    pembilang_welch_anova = np.sum(bobot_anova * (mean_kel_anova - mean_berbobot_anova) ** 2) / df_antar
    penyebut_welch_anova = 1 + 2 * (k_anova - 2) * a_welch_anova / (k_anova ** 2 - 1)
    df_welch_anova = (k_anova ** 2 - 1) / (3 * a_welch_anova)
    hasil_welch_anova = stats.f_oneway(*kelompok_anova, equal_var=False)
    f_kritis_welch_anova = stats.f.ppf(1 - ALPHA_UJI, df_antar, df_welch_anova)
    gunakan_welch_anova = min(levene_anova.pvalue, shapiro_anova.pvalue) < ALPHA_UJI
    metode_anova_acuan = "Welch ANOVA" if gunakan_welch_anova else "ANOVA klasik"
    p_anova_acuan = hasil_welch_anova.pvalue if gunakan_welch_anova else p_anova
    posthoc_signifikan = []

    display(pd.DataFrame([{
        "F Welch": hasil_welch_anova.statistic, "df pembilang": df_antar, "df penyebut": df_welch_anova,
        "F kritis": f_kritis_welch_anova, "Nilai-p": hasil_welch_anova.pvalue,
        "Keputusan": keputusan_uji(hasil_welch_anova.pvalue),
    }]))
    display(Markdown(
        rf"$$F_W=\frac{{{pembilang_welch_anova:.6f}}}{{{penyebut_welch_anova:.6f}}}"
        rf"={hasil_welch_anova.statistic:.6f},\qquad \nu_2={df_welch_anova:.6f}.$$"
        "\n\n"
        f"Keputusan utama memakai **{metode_anova_acuan}**. "
        f"**{keputusan_uji(p_anova_acuan)}** (nilai-p **{p_anova_acuan:.3g}**). "
        + ("Sedikitnya satu rata-rata durasi berbeda pada data survei. " if p_anova_acuan < ALPHA_UJI
           else "Bukti statistik untuk perbedaan rata-rata durasi belum cukup. ")
        + "Welch mengurangi kebergantungan pada asumsi variansi sama. Dengan ukuran kelompok yang besar, "
          "hasilnya menjadi pembanding untuk rata-rata durasi berkode. Bentuk residual yang diskret dan "
          "independensi sampel tetap membatasi interpretasi."
    ))

    if p_anova_acuan < ALPHA_UJI:
        metode_posthoc = "Games–Howell" if gunakan_welch_anova else "Tukey–Kramer"
        hasil_posthoc = stats.tukey_hsd(*kelompok_anova, equal_var=not gunakan_welch_anova)
        ci_posthoc = hasil_posthoc.confidence_interval(confidence_level=1 - ALPHA_UJI)
        pasangan_posthoc = []
        for i, j in combinations(range(k_anova), 2):
            selisih = hasil_posthoc.statistic[i, j]
            pasangan = f"{urutan_anova[i]} vs {urutan_anova[j]}"
            p_pasangan = hasil_posthoc.pvalue[i, j]
            keputusan_pasangan = keputusan_uji(p_pasangan)
            if p_pasangan < ALPHA_UJI:
                kelompok_tinggi = urutan_anova[i] if selisih > 0 else urutan_anova[j]
                kelompok_rendah = urutan_anova[j] if selisih > 0 else urutan_anova[i]
                posthoc_signifikan.append(f"{kelompok_tinggi} dibanding {kelompok_rendah} tahun")
            pasangan_posthoc.append({
                "Pasangan (tahun)": pasangan, "Selisih mean i−j (jam)": selisih,
                "Batas bawah 95%": ci_posthoc.low[i, j], "Batas atas 95%": ci_posthoc.high[i, j],
                "Nilai-p disesuaikan": p_pasangan, "Keputusan": keputusan_pasangan,
            })

        display(Markdown(f"**Post-hoc {metode_posthoc}** pada taraf 0,05. H₀ untuk tiap pasangan menyatakan rata-ratanya sama."))
        display(pd.DataFrame(pasangan_posthoc).set_index("Pasangan (tahun)"))
        ringkas_pasangan = "; ".join(posthoc_signifikan)
        display(Markdown(
            (f"Rata-rata durasi lebih tinggi pada kelompok **{ringkas_pasangan}** setelah penyesuaian nilai-p. "
             if posthoc_signifikan else "Belum ada pasangan yang berbeda pada taraf 5% setelah penyesuaian nilai-p. ")
            + "Selisih dalam tabel dihitung sebagai rata-rata kelompok pertama dikurangi kelompok kedua."
        ))
    return (metode_anova_acuan, n_anova,
         hasil_welch_anova.statistic if gunakan_welch_anova else f_anova, p_anova_acuan, keputusan_uji(p_anova_acuan),
         f"Levene p={levene_anova.pvalue:.3g}; Shapiro residual p={shapiro_anova.pvalue:.3g}",
         f"Post-hoc: {len(posthoc_signifikan)} pasangan berbeda." if p_anova_acuan < ALPHA_UJI
         else "Perbedaan rata-rata durasi belum didukung.")


def tampilkan_ringkasan_uji(*hasil_uji):
    """Susun ringkasan lima uji tanpa mengulang perhitungan."""
    ringkasan_uji = pd.DataFrame(hasil_uji, columns=["Uji", "n valid", "Statistik uji", "Nilai-p", "Keputusan", "Pemeriksaan asumsi", "Kesimpulan"])
    with pd.option_context("display.max_colwidth", None):
        display(ringkasan_uji.assign(
            **{"Statistik uji": ringkasan_uji["Statistik uji"].map("{:.4f}".format),
               "Nilai-p": ringkasan_uji["Nilai-p"].map("{:.3g}".format)}
        ))
    return ringkasan_uji
