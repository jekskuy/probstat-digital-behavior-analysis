"""Membaca, mengodekan, dan memeriksa data survei Fase 2."""

from dataclasses import dataclass
from pathlib import Path
import sys

import pandas as pd
from IPython.display import Markdown, display


@dataclass(frozen=True)
class VariabelSurvei:
    data: pd.DataFrame
    sumber: pd.DataFrame
    kolom_internet: str
    kolom_ai: str
    kolom_iat: list[str]
    kolom_sms: list[str]


@dataclass(frozen=True)
class DataBersih:
    data: pd.DataFrame
    sumber: pd.DataFrame
    internet_asli: pd.Series
    ai_asli: pd.Series
    jumlah_sms_terisi: pd.Series


def baca_excel(path_excel="Data Survei Tugas Besar Probstat 2026 (Fase 2).xlsx"):
    """Baca Sheet1 dan tampilkan informasi singkat berkas serta environment."""
    with pd.ExcelFile(Path(path_excel), engine="openpyxl") as workbook:
        print("Sheet tersedia:", ", ".join(workbook.sheet_names))
        data_asli = pd.read_excel(workbook, sheet_name="Sheet1")

    print(f"Sheet1: {len(data_asli)} baris data × {data_asli.shape[1]} kolom")
    print(f"Python: {sys.version.split()[0]} | pandas: {pd.__version__}")
    return data_asli


def siapkan_variabel(data_asli):
    """Temukan kolom yang diperlukan dan kodekan usia, jenis kelamin, serta durasi."""
    def cari_kolom(potongan):
        cocok = [judul for judul in data_asli.columns if potongan.casefold() in judul.casefold()]
        if len(cocok) != 1:
            raise ValueError(f"{potongan!r} cocok dengan {len(cocok)} judul kolom.")
        return cocok[0]


    kolom_jk = cari_kolom("Jenis kelamin")
    kolom_usia = cari_kolom("Usia (dalam tahun)")
    kolom_internet = cari_kolom("menggunakan Internet setiap hari")
    kolom_ai = cari_kolom("waktu yang Anda habiskan menggunakan layanan berbasis AI")
    awal_iat = data_asli.columns.get_loc(cari_kolom("online lebih lama dari yang direncanakan"))
    kolom_iat = data_asli.columns[awal_iat:awal_iat + 20].tolist()
    kolom_sms = [judul for judul in data_asli.columns if "terkait sms/wa penipuan" in judul.casefold()]

    if len(kolom_iat) != 20 or any(
        not judul.startswith(f"{nomor}. ") for nomor, judul in enumerate(kolom_iat, start=1)
    ):
        raise ValueError("Blok IAT harus terdiri dari 20 butir bernomor 1 sampai 20.")
    if len(kolom_sms) != 6:
        raise ValueError("Blok pengalaman SMS/WA harus terdiri dari enam butir.")

    kolom_sumber = [kolom_usia, kolom_jk, kolom_internet, kolom_ai, *kolom_iat, *kolom_sms]
    sumber = data_asli[kolom_sumber].replace(r"^\s*$", pd.NA, regex=True)

    kode_internet = {"< 1 jam": 0.5, **{f"{jam} jam": jam for jam in range(1, 9)}, "> 8 jam": 9}
    kode_ai = {"< 1 jam": 0.5, "1 s.d. < 2 jam": 1.5, "2 s.d. 4 jam": 3.0, "> 4 jam": 5.0}
    data = pd.DataFrame(index=data_asli.index)
    data["usia"] = pd.to_numeric(sumber[kolom_usia], errors="coerce")
    data["jk"] = sumber[kolom_jk]
    data["jam_internet"] = sumber[kolom_internet].map(kode_internet)
    data["jam_ai"] = sumber[kolom_ai].map(kode_ai)
    data["kel_usia"] = pd.cut(data["usia"], bins=[0, 25, 45, 200], labels=["≤25", "26–45", "≥46"])

    pemetaan_langsung = {
        "usia": kolom_usia,
        "jk": kolom_jk,
        "jam_internet": kolom_internet,
        "jam_ai": kolom_ai,
    }
    for variabel, judul in pemetaan_langsung.items():
        tidak_terkode = sumber[judul].notna() & data[variabel].isna()
        if tidak_terkode.any():
            raise ValueError(f"Jawaban {variabel} tidak dapat dikodekan: {sumber.loc[tidak_terkode, judul].unique().tolist()}")

    if not data["jk"].dropna().isin(["Laki-laki", "Perempuan"]).all():
        raise ValueError("Kolom jenis kelamin memuat kategori di luar label pada notebook contoh.")
    if (data["usia"].notna() & data["kel_usia"].isna()).any():
        raise ValueError("Ada usia terisi yang berada di luar batas pengelompokan notebook contoh.")
    return VariabelSurvei(data, sumber, kolom_internet, kolom_ai, kolom_iat, kolom_sms)


def hitung_iat_dan_status_korban(variabel):
    """Hitung skor dan status sesuai aturan kelengkapan yang disetujui."""
    data = variabel.data.copy()
    sumber = variabel.sumber
    kolom_iat, kolom_sms = variabel.kolom_iat, variabel.kolom_sms

    iat_mentah = sumber[kolom_iat]
    iat = iat_mentah.apply(pd.to_numeric, errors="coerce")
    butir_iat_valid = iat.isin(range(6))
    jumlah_iat_valid = butir_iat_valid.sum(axis=1)
    data["skor_iat"] = iat.where(butir_iat_valid).sum(axis=1, min_count=20)

    skor_terisi = data["skor_iat"].dropna()
    if not skor_terisi.between(0, 100).all() or not data["skor_iat"].notna().eq(jumlah_iat_valid.eq(20)).all():
        raise ValueError("Skor IAT gagal memenuhi syarat kelengkapan atau rentang 0–100.")

    sms = sumber[kolom_sms]
    label_korban = "Ya, pernah menjadi korban"
    label_sms = {"Tidak pernah", "Ya, Pernah menerima SMS/WA penipuan tersebut", label_korban}
    if (sms.notna() & ~sms.isin(label_sms)).any().any():
        raise ValueError("Butir SMS/WA memuat jawaban di luar kategori survei.")

    jumlah_sms_terisi = sms.notna().sum(axis=1)
    ada_korban = sms.isin([label_korban]).any(axis=1)
    sms_lengkap = jumlah_sms_terisi.eq(len(kolom_sms))
    data["korban"] = ada_korban.astype(float).where(ada_korban | sms_lengkap)
    sms_parsial = jumlah_sms_terisi.between(1, 5)

    print(f"Butir IAT terisi di luar skala 0–5: {int((iat_mentah.notna() & ~butir_iat_valid).sum().sum())}")
    print(f"Skor IAT valid dalam rentang 0–100: {len(skor_terisi)} dari {len(data)} responden.")
    return DataBersih(
        data, sumber, sumber[variabel.kolom_internet], sumber[variabel.kolom_ai],
        jumlah_sms_terisi,
    )


def tampilkan_kelengkapan(bersih, indeks_asli):
    """Tampilkan jumlah data terisi, valid, dan kosong."""
    data, sumber = bersih.data, bersih.sumber
    kelengkapan_sumber = pd.DataFrame({"Terisi": sumber.notna().sum(), "Kosong": sumber.isna().sum()})
    kelengkapan_sumber.index.name = "Kolom sumber"
    with pd.option_context("display.max_colwidth", None):
        display(kelengkapan_sumber)

    kelengkapan_variabel = pd.DataFrame({
        "Valid": data.notna().sum(),
        "Kosong": data.isna().sum(),
    })
    kelengkapan_variabel.index.name = "Variabel analisis"
    display(kelengkapan_variabel)

    if not data.index.equals(indeks_asli):
        raise ValueError("Indeks berubah selama penyiapan data.")


def tampilkan_kelengkapan_sms(bersih):
    """Rinci kelengkapan enam butir dan status pada jawaban parsial."""
    data, jumlah_sms_terisi = bersih.data, bersih.jumlah_sms_terisi
    sms_lengkap = jumlah_sms_terisi.eq(6)
    sms_parsial = jumlah_sms_terisi.between(1, 5)

    jumlah_parsial = int(sms_parsial.sum())
    parsial_korban = int((sms_parsial & data["korban"].eq(1)).sum())
    parsial_tidak_diketahui = int((sms_parsial & data["korban"].isna()).sum())

    ringkasan_sms = pd.DataFrame(
        {
            "Jumlah responden": [
                int(sms_lengkap.sum()),
                jumlah_parsial,
                parsial_korban,
                parsial_tidak_diketahui,
                int(jumlah_sms_terisi.eq(0).sum()),
            ]
        },
        index=[
            "Lengkap (6 butir)",
            "Parsial (1–5 butir)",
            "↳ Parsial dengan status 1",
            "↳ Parsial dengan status tidak diketahui",
            "Kosong (0 butir)",
        ],
    )
    ringkasan_sms.index.name = "Kelengkapan jawaban SMS/WA"
    display(ringkasan_sms)
    display(Markdown(
        f"Dari **{jumlah_parsial}** responden dengan jawaban parsial, **{parsial_korban}** berkode 1 dan "
        f"**{parsial_tidak_diketahui}** berstatus tidak diketahui karena belum mengisi semua butir "
        "dan tidak melaporkan pernah menjadi korban pada butir yang dijawab."
    ))


def tampilkan_ringkasan_transformasi(bersih):
    """Tampilkan pemetaan durasi dan frekuensinya secara agregat."""
    pasangan_durasi = {
        "Internet": (bersih.internet_asli, bersih.data["jam_internet"]),
        "AI": (bersih.ai_asli, bersih.data["jam_ai"]),
    }
    frekuensi = {}
    for variabel, (asli, kode) in pasangan_durasi.items():
        pemetaan = pd.DataFrame({"Jawaban asli": asli, "Durasi berkode (jam/hari)": kode})
        frekuensi[variabel] = pemetaan.value_counts(sort=False, dropna=False)
    display(pd.concat(frekuensi, names=["Variabel"]).reset_index(name="Jumlah responden"))
