"""Grafik deskriptif dan pengaturan gaya grafik yang dipakai bersama."""

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import numpy as np
import seaborn as sns
from IPython.display import Markdown, display

from .descriptive_statistics import format_angka


warna_biru = "#226A92"
warna_hijau = "#248576"


def judul_grafik(ax, judul, n):
    ax.set_title(f"{judul}\nSampel valid: n = {format_angka(n, 0)}", loc="left", pad=12)
    ax.set_axisbelow(True)


def atur_gaya_grafik():
    """Terapkan tema yang sama untuk semua grafik notebook."""
    sns.set_theme(
        context="notebook",
        style="whitegrid",
        rc={"axes.spines.top": False, "axes.spines.right": False, "grid.alpha": 0.35},
    )


def histogram_usia(data):
    """Tampilkan histogram usia responden."""
    usia_grafik = data["usia"].dropna()
    batas_awal_usia = 10 * (int(usia_grafik.min()) // 10)
    batas_akhir_usia = 10 * (int(usia_grafik.max()) // 10 + 1)
    tepi_usia = np.arange(batas_awal_usia, batas_akhir_usia + 1, 10)
    jumlah_usia, _ = np.histogram(usia_grafik, bins=tepi_usia)

    fig, ax = plt.subplots(figsize=(8.2, 4.4), layout="constrained")
    sns.histplot(x=usia_grafik, bins=tepi_usia, color=warna_biru, edgecolor="white", alpha=0.9, ax=ax)
    judul_grafik(ax, "Distribusi usia responden", len(usia_grafik))
    ax.set(xlabel="Usia (tahun)", ylabel="Jumlah responden", xticks=tepi_usia, xlim=(tepi_usia[0], tepi_usia[-1]))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.show()

    kelas_usia = int(jumlah_usia.argmax())
    display(Markdown(
        f"Kelompok usia **{tepi_usia[kelas_usia]}–{tepi_usia[kelas_usia + 1] - 1} tahun** paling banyak "
        f"pada histogram (**{format_angka(jumlah_usia[kelas_usia], 0)} responden**). "
        f"Median usia adalah **{format_angka(usia_grafik.median(), 0)} tahun**."
    ))


def histogram_iat(data):
    """Tampilkan histogram skor total IAT."""
    iat_grafik = data["skor_iat"].dropna()
    tepi_iat = np.arange(0, 101, 10)
    jumlah_iat, _ = np.histogram(iat_grafik, bins=tepi_iat)

    fig, ax = plt.subplots(figsize=(8.2, 4.4), layout="constrained")
    sns.histplot(x=iat_grafik, bins=tepi_iat, color=warna_hijau, edgecolor="white", alpha=0.9, ax=ax)
    judul_grafik(ax, "Distribusi skor total IAT", len(iat_grafik))
    ax.set(xlabel="Skor total IAT", ylabel="Jumlah responden", xticks=tepi_iat, xlim=(0, 100))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.show()

    kelas_iat = int(jumlah_iat.argmax())
    akhir_kelas_iat = tepi_iat[kelas_iat + 1] - int(kelas_iat < len(jumlah_iat) - 1)
    display(Markdown(
        f"Interval **{tepi_iat[kelas_iat]}–{akhir_kelas_iat}** memiliki frekuensi tertinggi "
        f"(**{format_angka(jumlah_iat[kelas_iat], 0)} responden**). Median skor total IAT "
        f"adalah **{format_angka(iat_grafik.median(), 0)}**."
    ))


def boxplot_iat_jenis_kelamin(data):
    """Bandingkan sebaran skor IAT menurut jenis kelamin."""
    iat_jk_grafik = data[["jk", "skor_iat"]].dropna()
    urutan_jk_grafik = ["Laki-laki", "Perempuan"]
    ukuran_jk_grafik = iat_jk_grafik.groupby("jk")["skor_iat"].size().reindex(urutan_jk_grafik)
    median_jk_grafik = iat_jk_grafik.groupby("jk")["skor_iat"].median()

    fig, ax = plt.subplots(figsize=(7.7, 4.8), layout="constrained")
    sns.boxplot(
        data=iat_jk_grafik, x="jk", y="skor_iat", hue="jk", order=urutan_jk_grafik,
        palette={"Laki-laki": warna_biru, "Perempuan": warna_hijau},
        dodge=False, legend=False, width=0.48, fliersize=3, ax=ax,
    )
    judul_grafik(ax, "Skor total IAT menurut jenis kelamin", len(iat_jk_grafik))
    ax.set_xticks(
        range(len(urutan_jk_grafik)),
        [f"{jk}\n(n = {format_angka(ukuran_jk_grafik.loc[jk], 0)})" for jk in urutan_jk_grafik],
    )
    ax.set(xlabel="Jenis kelamin", ylabel="Skor total IAT", ylim=(-2, 102), yticks=np.arange(0, 101, 20))
    plt.show()

    display(Markdown(
        f"Median skor IAT laki-laki adalah **{format_angka(median_jk_grafik.loc['Laki-laki'], 1)}**, "
        f"sedangkan median perempuan adalah **{format_angka(median_jk_grafik.loc['Perempuan'], 1)}**. "
        "Kotak pada grafik mencakup rentang kuartil pertama hingga kuartil ketiga."
    ))


def diagram_durasi_ai(durasi_ai_asli):
    """Tampilkan frekuensi kategori durasi AI asli."""
    urutan_ai_grafik = ["< 1 jam", "1 s.d. < 2 jam", "2 s.d. 4 jam", "> 4 jam"]
    ai_grafik = durasi_ai_asli.dropna()
    jumlah_ai_grafik = ai_grafik.value_counts().reindex(urutan_ai_grafik, fill_value=0)
    distribusi_ai_grafik = jumlah_ai_grafik.rename_axis("kategori").reset_index(name="frekuensi")

    fig, ax = plt.subplots(figsize=(8.6, 4.6), layout="constrained")
    sns.barplot(
        data=distribusi_ai_grafik, x="kategori", y="frekuensi",
        order=urutan_ai_grafik, color=warna_biru, errorbar=None, ax=ax,
    )
    ax.bar_label(
        ax.containers[0],
        labels=[f"{format_angka(n, 0)} ({format_angka(100 * n / len(ai_grafik), 1)}%)" for n in jumlah_ai_grafik],
        padding=5, fontsize=9,
    )
    judul_grafik(ax, "Distribusi kategori durasi penggunaan AI", len(ai_grafik))
    ax.set(xlabel="Durasi penggunaan AI per hari", ylabel="Jumlah responden", ylim=(0, jumlah_ai_grafik.max() * 1.20))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.show()

    kategori_ai_terbanyak = jumlah_ai_grafik.idxmax()
    jumlah_ai_terbanyak = jumlah_ai_grafik.loc[kategori_ai_terbanyak]
    display(Markdown(
        f"Kategori **{kategori_ai_terbanyak}** paling sering dipilih, yaitu oleh "
        f"**{format_angka(jumlah_ai_terbanyak, 0)} responden** "
        f"(**{format_angka(100 * jumlah_ai_terbanyak / len(ai_grafik))}%** dari jawaban valid)."
    ))


def scatter_internet_iat(data):
    """Tampilkan durasi internet berkode dan skor total IAT."""
    internet_iat_grafik = data[["jam_internet", "skor_iat"]].dropna()
    jam_grafik = internet_iat_grafik["jam_internet"]
    geser_x_grafik = np.random.default_rng(2026).uniform(-0.10, 0.10, size=len(internet_iat_grafik))
    titik_jam_grafik = sorted(jam_grafik.unique())

    fig, ax = plt.subplots(figsize=(8.8, 4.9), layout="constrained")
    sns.scatterplot(
        x=jam_grafik.to_numpy() + geser_x_grafik, y=internet_iat_grafik["skor_iat"].to_numpy(),
        color=warna_biru, s=23, alpha=0.32, linewidth=0, ax=ax,
    )
    judul_grafik(ax, "Durasi internet per hari dan skor total IAT", len(internet_iat_grafik))
    ax.set(
        xlabel="Durasi internet per hari (jam, hasil pengodean)", ylabel="Skor total IAT",
        xlim=(0.2, 9.3), ylim=(-2, 102), yticks=np.arange(0, 101, 20),
    )
    ax.set_xticks(titik_jam_grafik, [format_angka(jam, 0 if float(jam).is_integer() else 1) for jam in titik_jam_grafik])
    plt.show()

    iat_internet_singkat = internet_iat_grafik.loc[jam_grafik.le(3), "skor_iat"]
    iat_internet_lama = internet_iat_grafik.loc[jam_grafik.ge(7), "skor_iat"]
    display(Markdown(
        f"Pada pasangan data valid, median IAT pada durasi **≤3 jam** adalah "
        f"**{format_angka(iat_internet_singkat.median(), 1)}** "
        f"(n = {format_angka(len(iat_internet_singkat), 0)}). "
        f"Pada durasi **≥7 jam**, mediannya **{format_angka(iat_internet_lama.median(), 1)}** "
        f"(n = {format_angka(len(iat_internet_lama), 0)}). "
        "Titik digeser secara horizontal hingga ±0,10 jam agar tumpang tindih terlihat. "
        "Ringkasan memakai nilai durasi hasil pengodean sebelum penggeseran."
    ))
