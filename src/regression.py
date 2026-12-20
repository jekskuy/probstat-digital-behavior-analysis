"""Regresi OLS skor IAT, diagnostik, inferensi HC3, dan perbandingan model."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from scipy import stats

from .data_visualization import judul_grafik, warna_biru, warna_hijau
from .descriptive_statistics import format_angka


@dataclass(frozen=True)
class RegresiIAT:
    sampel_sederhana: pd.DataFrame
    sampel_berganda: pd.DataFrame
    model_sederhana: dict
    model_berganda: dict

    def model_menurut_nama(self):
        """Kembalikan nama model dalam urutan tampilan notebook."""
        return {"Sederhana": self.model_sederhana, "Berganda": self.model_berganda}


def ols_iat(sampel, prediktor):
    y = sampel["skor_iat"].to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(y)), sampel[prediktor].to_numpy(dtype=float)])
    n, jumlah_koefisien = x.shape
    k = jumlah_koefisien - 1
    df = n - jumlah_koefisien
    q, r = np.linalg.qr(x, mode="reduced")
    koef = np.linalg.solve(r, q.T @ y)
    r_inv = np.linalg.solve(r, np.eye(jumlah_koefisien))
    invers_xtx = r_inv @ r_inv.T
    prediksi = x @ koef
    residual = y - prediksi
    sse = residual @ residual
    sst = np.sum((y - y.mean()) ** 2)
    mse = sse / df
    f = ((sst - sse) / k) / mse

    return {
        "n": n, "k": k, "df": df, "prediktor": prediktor, "x": x, "y": y, "koef": koef,
        "invers_xtx": invers_xtx, "prediksi": prediksi, "residual": residual, "leverage": np.sum(q ** 2, axis=1),
        "sse": sse, "sst": sst, "mse": mse, "r2": 1 - sse / sst,
        "r2_adj": 1 - mse / (sst / (n - 1)), "f": f, "p_f": stats.f.sf(f, k, df),
    }


def tabel_koefisien(model, kovariansi):
    se = np.sqrt(np.diag(kovariansi))
    t = model["koef"] / se
    batas = stats.t.ppf(0.975, model["df"]) * se
    return pd.DataFrame({
        "Koefisien": model["koef"], "Standard error": se, "t": t,
        "Nilai-p": 2 * stats.t.sf(np.abs(t), model["df"]),
        "CI 95% bawah": model["koef"] - batas, "CI 95% atas": model["koef"] + batas,
    }, index=pd.Index(["Konstanta", *model["prediktor"]], name="Koefisien"))


def ringkas_model(model):
    return {
        "n valid": model["n"], "R²": model["r2"], "R² disesuaikan": model["r2_adj"],
        "SE residual": np.sqrt(model["mse"]), "F klasik": model["f"],
        "df pembilang": model["k"], "df penyebut": model["df"], "Nilai-p F": model["p_f"],
    }


def estimasi_model_iat(data):
    """Estimasi OLS sederhana dan berganda dengan observasi lengkap per model."""
    prediktor_sederhana = ["jam_internet"]
    prediktor_berganda = ["jam_internet", "usia", "jam_ai"]
    sampel_sederhana = data[["skor_iat", *prediktor_sederhana]].dropna()
    sampel_berganda = data[["skor_iat", *prediktor_berganda]].dropna()
    model_sederhana = ols_iat(sampel_sederhana, prediktor_sederhana)
    model_berganda = ols_iat(sampel_berganda, prediktor_berganda)
    return RegresiIAT(sampel_sederhana, sampel_berganda, model_sederhana, model_berganda)


def tampilkan_regresi_sederhana(hasil):
    """Tampilkan substitusi, tabel koefisien, dan garis regresi sederhana."""
    sampel_sederhana, model_sederhana = hasil.sampel_sederhana, hasil.model_sederhana

    x_iat_sederhana = sampel_sederhana["jam_internet"].to_numpy()
    y_iat_sederhana = model_sederhana["y"]
    xbar_iat_sederhana, ybar_iat_sederhana = x_iat_sederhana.mean(), y_iat_sederhana.mean()
    sxx_iat = np.sum((x_iat_sederhana - xbar_iat_sederhana) ** 2)
    sxy_iat = (x_iat_sederhana - xbar_iat_sederhana) @ (y_iat_sederhana - ybar_iat_sederhana)
    b0_iat_sederhana, b1_iat_sederhana = model_sederhana["koef"]
    se_iat_sederhana = np.sqrt(model_sederhana["mse"])

    display(Markdown(
        rf"$$b_1=\frac{{{sxy_iat:.6f}}}{{{sxx_iat:.6f}}}={b1_iat_sederhana:.6f},"
        rf"\qquad b_0={ybar_iat_sederhana:.6f}-({b1_iat_sederhana:.6f})({xbar_iat_sederhana:.6f})"
        rf"={b0_iat_sederhana:.6f}.$$"
        "\n\n"
        rf"$$s_e=\sqrt{{\frac{{{model_sederhana['sse']:.6f}}}{{{model_sederhana['df']}}}}}={se_iat_sederhana:.6f},"
        rf"\qquad SE(b_1)=\frac{{{se_iat_sederhana:.6f}}}{{\sqrt{{{sxx_iat:.6f}}}}}.$$"
        "\n\n"
        rf"$$\widehat{{IAT}}={b0_iat_sederhana:.6f}{b1_iat_sederhana:+.6f}\,X.$$"
    ))
    display(tabel_koefisien(model_sederhana, model_sederhana["mse"] * model_sederhana["invers_xtx"]))
    display(pd.DataFrame([ringkas_model(model_sederhana)]))

    fig, ax = plt.subplots(figsize=(8.6, 4.8), layout="constrained")
    geser_regresi = np.random.default_rng(2026).uniform(-0.10, 0.10, size=model_sederhana["n"])
    ax.scatter(x_iat_sederhana + geser_regresi, y_iat_sederhana, s=16, alpha=0.26,
               color=warna_biru, linewidths=0, label="Skor IAT")
    x_garis_regresi = np.array([x_iat_sederhana.min(), x_iat_sederhana.max()])
    ax.plot(x_garis_regresi, b0_iat_sederhana + b1_iat_sederhana * x_garis_regresi,
            color="#A34B31", linewidth=2.3, label="Garis OLS")
    ax.set(xlabel="Durasi internet per hari (jam, hasil pengodean)", ylabel="Skor total IAT", ylim=(-2, 102))
    judul_grafik(ax, "Regresi linear sederhana skor IAT", model_sederhana["n"])
    ax.legend(loc="upper left")
    plt.show()

    display(Markdown(
        f"Pada model sederhana, setiap kenaikan satu unit durasi internet berkode berkaitan dengan "
        f"prediksi skor IAT yang lebih tinggi **{format_angka(b1_iat_sederhana)} poin**. Intercept "
        f"**{format_angka(b0_iat_sederhana)}** adalah prediksi pada durasi berkode nol, di luar rentang "
        f"observasi. Model menjelaskan **{format_angka(100 * model_sederhana['r2'])}%** variasi skor IAT "
        "dalam sampelnya. Titik digeser horizontal hingga ±0,10 jam hanya untuk tampilan grafik."
    ))


def tampilkan_regresi_berganda(hasil):
    """Tampilkan matriks persamaan normal, hasil regresi berganda, dan VIF."""
    model_berganda = hasil.model_berganda
    prediktor_berganda = model_berganda['prediktor']

    b0_iat_berganda, b1_iat_berganda, b2_iat_berganda, b3_iat_berganda = model_berganda["koef"]
    x_iat_berganda = model_berganda["x"]
    nama_matriks_iat = ["Konstanta", *prediktor_berganda]

    display(Markdown(r"**Nilai yang disubstitusikan pada persamaan normal** $(X^\top X)\mathbf b=X^\top\mathbf y$"))
    matriks_iat = pd.DataFrame(x_iat_berganda.T @ x_iat_berganda, index=nama_matriks_iat, columns=nama_matriks_iat)
    matriks_iat["Xᵀy"] = x_iat_berganda.T @ model_berganda["y"]
    display(matriks_iat.round(4))

    display(Markdown(
        rf"$$\widehat{{IAT}}={b0_iat_berganda:.6f}{b1_iat_berganda:+.6f}X_1"
        rf"{b2_iat_berganda:+.6f}X_2{b3_iat_berganda:+.6f}X_3.$$"
        "\n\n"
        rf"$$F=\frac{{({model_berganda['sst']:.6f}-{model_berganda['sse']:.6f})/{model_berganda['k']}}}"
        rf"{{{model_berganda['sse']:.6f}/{model_berganda['df']}}}={model_berganda['f']:.6f}.$$"
    ))
    display(tabel_koefisien(model_berganda, model_berganda["mse"] * model_berganda["invers_xtx"]))
    display(pd.DataFrame([ringkas_model(model_berganda)]))

    baris_vif_iat = []
    for j, nama in enumerate(prediktor_berganda, start=1):
        target = x_iat_berganda[:, j]
        lainnya = np.delete(x_iat_berganda, j, axis=1)
        prediksi_target = lainnya @ np.linalg.lstsq(lainnya, target, rcond=None)[0]
        rasio_sisa = np.sum((target - prediksi_target) ** 2) / np.sum((target - target.mean()) ** 2)
        baris_vif_iat.append((nama, 1 - rasio_sisa, 1 / rasio_sisa))

    vif_iat = pd.DataFrame(baris_vif_iat, columns=["Prediktor", "R² bantu", "VIF"]).set_index("Prediktor")
    display(vif_iat.round(4))

    display(Markdown(
        "Dengan prediktor lain tetap, setiap kenaikan satu unit berkode durasi internet berkaitan dengan "
        f"perubahan prediksi IAT **{format_angka(b1_iat_berganda, 3)} poin**. Setiap tambahan satu tahun usia "
        f"berkaitan dengan perubahan **{format_angka(b2_iat_berganda, 3)} poin**, dan setiap kenaikan satu unit "
        f"berkode durasi AI berkaitan dengan perubahan **{format_angka(b3_iat_berganda, 3)} poin**. "
        f"Intercept **{format_angka(b0_iat_berganda, 3)}** adalah prediksi saat semua prediktor nol, di luar "
        f"rentang data. Uji F klasik menghasilkan nilai-p **{model_berganda['p_f']:.3g}**. "
        f"VIF maksimum **{format_angka(vif_iat['VIF'].max(), 3)}** berada di bawah pedoman 5."
    ))
    return vif_iat


def diagnostik_iat(model):
    x, e, h = model["x"], model["residual"], model["leverage"]
    u = e ** 2 / np.mean(e ** 2)
    u_hat = x @ np.linalg.lstsq(x, u, rcond=None)[0]
    ess_bantu = np.sum((u_hat - u.mean()) ** 2)
    sst_bantu = np.sum((u - u.mean()) ** 2)
    bp = ess_bantu / 2
    koenker = model["n"] * ess_bantu / sst_bantu
    cook = (e ** 2 / ((model["k"] + 1) * model["mse"])) * h / (1 - h) ** 2
    shapiro = stats.shapiro(e)
    return {
        "bp": bp, "p_bp": stats.chi2.sf(bp, model["k"]),
        "koenker": koenker, "p_koenker": stats.chi2.sf(koenker, model["k"]),
        "cook": cook, "ambang_cook": 4 / model["n"], "shapiro": shapiro,
        "skew": stats.skew(e, bias=False),
    }


def tampilkan_diagnostik_regresi(hasil):
    """Periksa residual, normalitas, heteroskedastisitas, dan pengaruh pada kedua model."""
    model_regresi_iat = hasil.model_menurut_nama()
    diag_regresi_iat = {nama: diagnostik_iat(model) for nama, model in model_regresi_iat.items()}
    baris_diagnostik = []
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 7.5), layout="constrained")
    for (nama, model), (ax_res, ax_qq, ax_cook) in zip(model_regresi_iat.items(), axes, strict=True):
        diag = diag_regresi_iat[nama]
        prediksi, residual = model["prediksi"], model["residual"]
        ax_res.scatter(prediksi, residual, s=12, alpha=0.25, color=warna_biru, linewidths=0)
        kelompok_res = pd.qcut(prediksi, q=8, duplicates="drop")
        pola_res = pd.DataFrame({"Prediksi": prediksi, "Residual": residual}).groupby(kelompok_res, observed=True).mean()
        ax_res.plot(pola_res["Prediksi"], pola_res["Residual"], "o-", color="#A34B31", label="Rata-rata per kuantil")
        ax_res.axhline(0, color="#475569", linestyle="--", linewidth=1)
        ax_res.set(title=f"{nama} · residual vs prediksi", xlabel="Skor IAT prediksi", ylabel="Residual (poin)")
        ax_res.legend(fontsize=8)

        (qq_q, qq_e), (qq_m, qq_b, _) = stats.probplot(residual, dist="norm")
        ax_qq.scatter(qq_q, qq_e, s=12, alpha=0.55, color=warna_biru, linewidths=0)
        ax_qq.plot(qq_q, qq_b + qq_m * qq_q, "--", color="#A34B31", linewidth=1.5)
        ax_qq.set(title=f"{nama} · Q–Q residual", xlabel="Kuantil normal baku", ylabel="Kuantil residual (poin)")

        cook_urut = np.sort(diag["cook"])[::-1]
        peringkat_cook = np.arange(1, model["n"] + 1)
        ax_cook.scatter(peringkat_cook, cook_urut, s=10, alpha=0.40, color=warna_hijau, linewidths=0)
        ax_cook.axhline(diag["ambang_cook"], color="#A34B31", linestyle="--", label="Ambang 4/n")
        ax_cook.set(title=f"{nama} · Cook’s distance", xlabel="Peringkat Cook’s D (terbesar dahulu)", ylabel="Cook’s D")
        ax_cook.legend(fontsize=8)

        baris_diagnostik.append({
            "Model": nama, "n": model["n"], "Residual rata-rata minimum per kuantil": pola_res["Residual"].min(),
            "Residual rata-rata maksimum per kuantil": pola_res["Residual"].max(),
            "Shapiro W": diag["shapiro"].statistic, "Nilai-p Shapiro": diag["shapiro"].pvalue,
            "Skewness residual": diag["skew"], "BP klasik LM": diag["bp"], "Nilai-p BP": diag["p_bp"],
            "BP–Koenker LM": diag["koenker"], "df BP": model["k"], "Nilai-p BP–Koenker": diag["p_koenker"],
            "Ambang Cook 4/n": diag["ambang_cook"], "Jumlah Cook > 4/n": int(np.sum(diag["cook"] > diag["ambang_cook"])),
            "Cook maksimum": diag["cook"].max(),
        })

    fig.suptitle("Diagnostik model regresi skor IAT", fontsize=15)
    plt.show()

    tabel_diagnostik_iat = pd.DataFrame(baris_diagnostik).set_index("Model")
    display(tabel_diagnostik_iat.T)
    for nama, diag in diag_regresi_iat.items():
        baris = tabel_diagnostik_iat.loc[nama]
        display(Markdown(
            f"**{nama}.** Rata-rata residual per kuantil prediksi berkisar dari "
            f"**{format_angka(baris['Residual rata-rata minimum per kuantil'])}** hingga "
            f"**{format_angka(baris['Residual rata-rata maksimum per kuantil'])} poin**. "
            f"Shapiro–Wilk menghasilkan nilai-p **{diag['shapiro'].pvalue:.3g}**. "
            f"BP–Koenker menghasilkan nilai-p **{diag['p_koenker']:.3g}**. "
            f"Cook’s D maksimum **{format_angka(diag['cook'].max(), 4)}** dan "
            f"**{int(baris['Jumlah Cook > 4/n'])}** observasi melampaui ambang pemeriksaan."
        ))

    display(Markdown(
        "**Linearitas.** Rata-rata residual menyimpang dari nol pada beberapa bagian kurva, dengan "
        "penyimpangan yang lebih kecil pada model berganda. Model linear merangkum hubungan rata-rata, "
        "tetapi masih menyisakan pola lokal pada rentang prediksi. "
        "**Normalitas dan variansi.** Ekor pada kedua Q–Q plot menyimpang dari garis normal. Shapiro–Wilk "
        "mendukung diagnosis tersebut, sementara kedua versi Breusch–Pagan menunjukkan bukti heteroskedastisitas. "
        "**Pengaruh.** Observasi yang melewati ambang Cook ditandai untuk pemeriksaan. Semua observasi valid "
        "tetap dipertahankan."
    ))
    return tabel_diagnostik_iat


def tampilkan_inferensi_hc3(hasil):
    """Tampilkan galat baku, interval dan uji simultan robust HC3."""
    model_regresi_iat = hasil.model_menurut_nama()

    hc3_regresi_iat = {}
    for nama, model in model_regresi_iat.items():
        x, inv = model["x"], model["invers_xtx"]
        bobot_hc3 = (model["residual"] / (1 - model["leverage"])) ** 2
        kov_hc3 = inv @ (x.T @ (x * bobot_hc3[:, None])) @ inv
        tabel_hc3 = tabel_koefisien(model, kov_hc3)
        tabel_hc3.insert(1, "SE klasik", np.sqrt(np.diag(model["mse"] * inv)))
        tabel_hc3 = tabel_hc3.rename(columns={"Standard error": "SE HC3"})
        slope = model["koef"][1:]
        f_hc3 = (slope @ np.linalg.solve(kov_hc3[1:, 1:], slope)) / model["k"]
        p_hc3 = stats.f.sf(f_hc3, model["k"], model["df"])
        hc3_regresi_iat[nama] = {"koefisien": tabel_hc3, "f": f_hc3, "p": p_hc3}
        display(Markdown(
            f"**Model {nama.lower()}**. Wald HC3 berbentuk F = **{format_angka(f_hc3, 4)}**, "
            f"df = ({model['k']}, {model['df']}), nilai-p **{p_hc3:.3g}**."
        ))
        display(tabel_hc3)

    p_hc3_berganda = hc3_regresi_iat["Berganda"]["koefisien"]["Nilai-p"].drop("Konstanta")
    signifikan_hc3 = [prediktor for prediktor, p in p_hc3_berganda.items() if p < 0.05]
    display(Markdown(
        "Pada model berganda, prediktor dengan nilai-p HC3 di bawah 0,05 adalah "
        f"**{', '.join(signifikan_hc3) if signifikan_hc3 else 'tidak ada'}**. "
        "Tabel menggunakan koefisien yang sama dengan OLS. Nilai-p dan interval berubah karena galat baku "
        "dihitung ulang dengan HC3."
    ))
    return hc3_regresi_iat


def bandingkan_model_regresi(hasil):
    """Bandingkan kecocokan model termasuk pada responden yang sama."""
    model_sederhana, model_berganda = hasil.model_sederhana, hasil.model_berganda
    sampel_berganda = hasil.sampel_berganda
    prediktor_sederhana = model_sederhana['prediktor']

    model_sederhana_sama = ols_iat(sampel_berganda, prediktor_sederhana)
    banding_regresi_iat = pd.DataFrame({
        "Sederhana · sampel tersedia": ringkas_model(model_sederhana),
        "Berganda · sampel tersedia": ringkas_model(model_berganda),
        "Sederhana · sampel berganda": ringkas_model(model_sederhana_sama),
        "Berganda · sampel yang sama": ringkas_model(model_berganda),
    }).T[["n valid", "R²", "R² disesuaikan"]]
    banding_regresi_iat["n valid"] = banding_regresi_iat["n valid"].astype(int)
    display(banding_regresi_iat.round(6))

    delta_r2_iat = model_berganda["r2"] - model_sederhana_sama["r2"]
    delta_adj_iat = model_berganda["r2_adj"] - model_sederhana_sama["r2_adj"]
    display(Markdown(
        f"Perbandingan langsung menggunakan **{format_angka(model_berganda['n'], 0)}** responden yang sama. "
        f"Penambahan usia dan durasi AI mengubah R² sebesar **{format_angka(100 * delta_r2_iat)} poin persentase** "
        f"dan R² disesuaikan sebesar **{format_angka(100 * delta_adj_iat)} poin persentase**. "
        + ("Kenaikan kedua ukuran menunjukkan model berganda menjelaskan lebih banyak variasi skor IAT "
           "pada responden yang sama. " if delta_adj_iat > 0 else
           "Ukuran yang telah disesuaikan tidak meningkat setelah memperhitungkan tambahan prediktor. ")
        + "Kecocokan dalam sampel tidak mengukur kinerja prediksi pada responden baru."
    ))
    return banding_regresi_iat
