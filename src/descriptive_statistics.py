"""Statistika deskriptif dan tabel frekuensi variabel bersih."""

import pandas as pd
from IPython.display import Markdown, display


def format_angka(nilai, desimal=2):
    if pd.isna(nilai):
        return "tidak tersedia"
    return f"{nilai:,.{desimal}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def tabel_frekuensi(jawaban, urutan, nama):
    valid = jawaban.dropna()
    frekuensi = valid.value_counts(sort=False).reindex(urutan, fill_value=0)
    tabel = pd.DataFrame({
        "Frekuensi": frekuensi,
        "Persentase (%)": (100 * frekuensi / valid.size).round(2),
    })
    tabel.index.name = nama
    return tabel


def ringkas_variabel_numerik(data):
    """Hitung dan tampilkan ringkasan numerik tanpa pembulatan pada nilai kembalian."""
    label_numerik = {
        "usia": "Usia (tahun)",
        "jam_internet": "Internet (jam/hari)",
        "jam_ai": "AI (jam/hari)",
        "skor_iat": "Skor IAT",
    }
    baris_numerik = {}
    for variabel, label in label_numerik.items():
        x = data[variabel].dropna()
        baris_numerik[label] = {
            "n": x.size,
            "Mean": x.mean(),
            "Median": x.median(),
            "Modus": "; ".join(format_angka(v, 0 if float(v).is_integer() else 1) for v in x.mode()),
            "Minimum": x.min(),
            "Maksimum": x.max(),
            "Variansi sampel": x.var(ddof=1),
            "Standar deviasi sampel": x.std(ddof=1),
            "Q1": x.quantile(0.25, interpolation="linear"),
            "Q3": x.quantile(0.75, interpolation="linear"),
        }

    deskriptif = pd.DataFrame.from_dict(baris_numerik, orient="index")
    deskriptif.index.name = "Variabel"
    display(deskriptif.round(2))

    usia = deskriptif.loc["Usia (tahun)"]
    internet = deskriptif.loc["Internet (jam/hari)"]
    ai = deskriptif.loc["AI (jam/hari)"]
    iat_total = deskriptif.loc["Skor IAT"]
    display(Markdown(
        f"Median usia responden adalah **{format_angka(usia['Median'], 0)} tahun**. "
        f"Rata-rata durasi setelah pengodean adalah **{format_angka(internet['Mean'])} jam/hari** "
        f"untuk internet dan **{format_angka(ai['Mean'])} jam/hari** untuk AI. "
        f"Dari **{format_angka(iat_total['n'], 0)}** skor IAT valid, rata-ratanya "
        f"**{format_angka(iat_total['Mean'])}** dengan simpangan baku "
        f"**{format_angka(iat_total['Standar deviasi sampel'])}**. "
        f"Separuh tengah skor berada di antara kuartil **{format_angka(iat_total['Q1'])}** "
        f"dan **{format_angka(iat_total['Q3'])}**."
    ))
    return deskriptif


def ringkas_variabel_kategorik(data):
    """Hitung dan tampilkan frekuensi serta persentase kategori."""
    frekuensi_jk = tabel_frekuensi(data["jk"], ["Laki-laki", "Perempuan"], "Jenis kelamin")
    frekuensi_usia = tabel_frekuensi(data["kel_usia"], ["≤25", "26–45", "≥46"], "Kelompok usia (tahun)")
    nama_bukan_korban = "Tidak melaporkan menjadi korban SMS/WA (0)"
    nama_korban = "Pernah menjadi korban (1)"
    nama_tidak_diketahui = "Tidak diketahui (NaN)"
    status_korban = data["korban"].map({0: nama_bukan_korban, 1: nama_korban}).fillna(nama_tidak_diketahui)
    frekuensi_korban = tabel_frekuensi(
        status_korban,
        [nama_bukan_korban, nama_korban, nama_tidak_diketahui],
        "Status korban SMS/WA",
    ).rename(columns={"Persentase (%)": "% dari seluruh responden"})
    jumlah_status_valid = data["korban"].count()
    persen_status_valid = frekuensi_korban["Frekuensi"].drop(index=nama_tidak_diketahui)
    frekuensi_korban["% dari status valid"] = (100 * persen_status_valid / jumlah_status_valid).round(2)

    display(frekuensi_jk)
    display(Markdown(
        f"Dari **{format_angka(data['jk'].count(), 0)}** responden dengan jawaban valid, "
        f"**{format_angka(frekuensi_jk.loc['Laki-laki', 'Persentase (%)'])}%** adalah laki-laki dan "
        f"**{format_angka(frekuensi_jk.loc['Perempuan', 'Persentase (%)'])}%** adalah perempuan."
    ))

    display(frekuensi_usia)
    kelompok_terbesar = frekuensi_usia["Frekuensi"].idxmax()
    display(Markdown(
        f"Kelompok usia **{kelompok_terbesar} tahun** paling banyak dalam data survei, dengan "
        f"**{format_angka(frekuensi_usia.loc[kelompok_terbesar, 'Frekuensi'], 0)}** responden "
        f"(**{format_angka(frekuensi_usia.loc[kelompok_terbesar, 'Persentase (%)'])}%** dari usia valid)."
    ))

    display(frekuensi_korban)
    display(Markdown(
        f"Status korban diketahui untuk **{format_angka(jumlah_status_valid, 0)}** dari "
        f"**{format_angka(len(data), 0)}** responden (**{format_angka(100 * jumlah_status_valid / len(data))}%**). "
        f"Di antara status valid, **{format_angka(frekuensi_korban.loc[nama_korban, 'Frekuensi'], 0)}** "
        f"(**{format_angka(frekuensi_korban.loc[nama_korban, '% dari status valid'])}%**) pernah menjadi korban dan "
        f"**{format_angka(frekuensi_korban.loc[nama_bukan_korban, 'Frekuensi'], 0)}** "
        f"(**{format_angka(frekuensi_korban.loc[nama_bukan_korban, '% dari status valid'])}%**) tidak melaporkan menjadi korban dari keenam modus SMS/WA. "
        f"Sebanyak **{format_angka(frekuensi_korban.loc[nama_tidak_diketahui, 'Frekuensi'], 0)}** responden "
        f"(**{format_angka(frekuensi_korban.loc[nama_tidak_diketahui, '% dari seluruh responden'])}%** dari seluruh responden) "
        "berstatus tidak diketahui."
    ))
    return frekuensi_jk, frekuensi_usia, frekuensi_korban
