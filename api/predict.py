from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

MODELS = Path(__file__).resolve().parent / "models"
model = joblib.load(MODELS / "model_diabetes.pkl")
fitur = joblib.load(MODELS / "fitur.pkl")
meta = json.loads((MODELS / "meta.json").read_text())


def tensi_tinggi(t):
    if t["cara"] == "angka":
        return 1 if (t["sistolik"] >= 130 or t["diastolik"] >= 80) else 0
    return {"tinggi": 1, "normal": 0, "rendah": 0}.get(t["nilai"], np.nan)


def buat_baris(p):
    bmi = p["berat_kg"] / (p["tinggi_cm"] / 100) ** 2
    return pd.DataFrame([{
        "RIDAGEYR": p["umur"],
        "laki": 1 if p["jenis_kelamin"] == "L" else 0,
        "bmi": bmi,
        "keluarga": {"ya": 1, "tidak": 0}.get(p["keluarga_diabetes"], np.nan),
        "tensi_tinggi": tensi_tinggi(p["tensi"]),
    }], columns=fitur)


def tingkat_dari(prob):
    rendah, sedang = meta["batas"]
    if prob <= rendah:
        return "rendah"
    if prob <= sedang:
        return "sedang"
    return "tinggi"


def prediksi_dasar(p):
    prob = float(model.predict_proba(buat_baris(p))[0, 1])
    return prob, tingkat_dari(prob)

ACUAN = {"RIDAGEYR": 45, "bmi": 25, "keluarga": 0, "tensi_tinggi": 0}

TEKS = {
    "RIDAGEYR": ("Risiko mulai naik sekitar umur 45 tahun dan makin besar seiring bertambahnya umur.",
                 "Di bawah umur 45 tahun, kemungkinannya biasanya lebih kecil.", False, None),
    "bmi": ("Berat badan berlebih membuat tubuh kurang peka terhadap insulin.",
            "Berat badan yang tidak berlebih membantu menjaga gula darah.", True, None),
    "keluarga": ("Faktor keturunan dan kebiasaan keluarga ikut berpengaruh.",
                 "", False, None),
    "tensi_tinggi": ("Tensi tinggi sering muncul bersamaan dengan gula darah tinggi.",
                     "", True, "Bisa ditangani bersama dokter."),
}

LANGKAH = {
    "tinggi": {"judul": "Sebaiknya periksa gula darah dalam waktu dekat",
               "isi": "Datang ke Puskesmas, klinik, atau laboratorium untuk tes gula darah puasa atau HbA1c. Sebagian besar orang di tingkat ini ternyata gula darahnya tidak tinggi, tapi hanya tes darah yang bisa memastikan."},
    "sedang": {"judul": "Jadwalkan cek gula darah",
               "isi": "Periksa gula darah puasa atau HbA1c di Puskesmas, klinik, atau laboratorium saat ada waktu."},
    "rendah": {"judul": "Tetap cek secara berkala",
               "isi": "Risikomu tergolong rendah saat ini. Tetap periksa gula darah secara berkala, terutama kalau umurmu 35 tahun ke atas atau kondisimu berubah."},
}


def koma(x):
    return f"{x:.1f}".replace(".", ",")


def kategori_bmi(b):
    if b < 18.5:
        return "berat badan kurang"
    if b < 25:
        return "berat badan normal"
    if b < 30:
        return "berat badan berlebih"
    return "obesitas"


def faktor_penjelas(p, baris):
    skala = dict(zip(fitur, model.named_steps["standardscaler"].scale_))
    koef = dict(zip(fitur, model.named_steps["logisticregression"].coef_[0]))
    bmi = float(baris["bmi"].iloc[0])
    nama = {
        "RIDAGEYR": f"Umur {int(p['umur'])} tahun",
        "bmi": f"BMI {koma(bmi)} ({kategori_bmi(bmi)})",
        "keluarga": "Ada keluarga dekat dengan diabetes",
        "tensi_tinggi": "Tensi tinggi",
    }
    hasil = []
    for kunci, (naik, turun, bisa_diubah, catatan) in TEKS.items():
        nilai = baris[kunci].iloc[0]
        if pd.isna(nilai):
            continue
        k = koef[kunci] * (nilai - ACUAN[kunci]) / skala[kunci]
        if abs(k) < 0.1 or (k < 0 and not turun):
            continue
        item = {"nama": nama[kunci], "arah": "naik" if k > 0 else "turun",
                "bisa_diubah": bisa_diubah, "penjelasan": naik if k > 0 else turun,
                "_k": abs(k)}
        if catatan and k > 0:
            item["catatan_ubah"] = catatan
        hasil.append(item)
    hasil.sort(key=lambda f: f["_k"], reverse=True)
    for f in hasil:
        del f["_k"]
    return hasil



def simulasi_bmi(p, prob):
    tinggi_m = p["tinggi_cm"] / 100
    bmi = p["berat_kg"] / tinggi_m ** 2
    if bmi < 25:
        return []
    target = 29.9 if bmi >= 30 else 24.9
    berat_baru = int(target * tinggi_m ** 2)
    baru = float(model.predict_proba(buat_baris({**p, "berat_kg": berat_baru}))[0, 1])
    if baru >= prob:
        return []
    return [{"judul": f"Kalau berat badanmu turun ke sekitar {berat_baru} kg",
             "dari_100_baru": round(baru * 100, 1),
             "catatan": f"Itu BMI sekitar {koma(target)}, satu kategori lebih rendah dari sekarang."}]

SUMBER = {
    "tes": ("CDC: Diabetes testing", "https://www.cdc.gov/diabetes/diabetes-testing/index.html"),
    "alat": ("NIDDK: Diabetes tests and diagnosis", "https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis"),
    "gerak": ("CDC: Prediabetes", "https://www.cdc.gov/diabetes/prevention-type-2/prediabetes-prevent-type-2.html"),
    "berat": ("CDC: Lifestyle change program", "https://www.cdc.gov/diabetes/hcp/lifestyle-change-program/index.html"),
    "ada_tensi": ("ADA Standards of Care 2023, tabel 2.3", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9810477/table/T2.3"),
    "ada_bmi": ("ADA Standards of Care 2024, tabel 2.4", "https://pmc.ncbi.nlm.nih.gov/articles/PMC10725812/table/T2.4"),
}


def butir(judul, isi, kunci):
    nama, url = SUMBER[kunci]
    return {"judul": judul, "isi": isi, "sumber_nama": nama, "sumber_url": url}


def saran_untuk(p, baris, tingkat):
    bmi = float(baris["bmi"].iloc[0])
    daftar = []
    if tingkat == "rendah":
        daftar.append(butir(
            "Cek berkala mulai umur 35",
            "Pedoman ADA menyarankan orang dewasa mulai tes gula darah di umur 35 tahun, atau lebih awal kalau ada faktor risiko.",
            "ada_bmi"))
    else:
        daftar.append(butir(
            "Tes yang biasanya dilakukan",
            "Biasanya HbA1c (tidak perlu puasa) atau gula darah puasa. HbA1c 6,5% atau lebih, atau gula darah puasa 126 mg/dL atau lebih, menunjukkan diabetes. HbA1c 5,7 sampai 6,4% disebut prediabetes. Kalau pernah dites di acara kesehatan atau apotek, tetap periksakan ke dokter.",
            "tes"))
        daftar.append(butir(
            "Alat cek gula darah di rumah tidak cukup",
            "Alat yang dijual bebas tidak bisa memastikan diabetes. Hanya tes darah di fasilitas kesehatan yang bisa.",
            "alat"))
    if bmi >= 25:
        lo, hi = round(p["berat_kg"] * 0.05), round(p["berat_kg"] * 0.07)
        daftar.append(butir(
            "Turunkan sedikit berat badan",
            f"Menurunkan 5 sampai 7% berat badan (untukmu sekitar {lo} sampai {hi} kg), bersama aktivitas fisik, menurunkan kejadian diabetes tipe 2 sampai 58% dalam penelitian pada orang dengan prediabetes. Bicarakan target yang aman dengan dokter atau ahli gizi.",
            "berat"))
    elif bmi >= 23:
        daftar.append(butir(
            "Batas BMI untuk orang Asia lebih rendah",
            "Pedoman ADA memakai batas BMI 23 (bukan 25) untuk orang keturunan Asia, karena risiko bisa sudah naik di BMI yang lebih rendah. BMI kamu ada di antara 23 dan 25.",
            "ada_bmi"))
    if baris["tensi_tinggi"].iloc[0] == 1:
        daftar.append(butir(
            "Pantau tensi secara rutin",
            "Tensi 130/80 atau lebih termasuk faktor yang dipertimbangkan pedoman ADA saat memutuskan tes gula darah. Pantau tensimu dan bicarakan dengan dokter.",
            "ada_tensi"))
    daftar.append(butir(
        "Bergerak secara teratur",
        "Sasarannya sekitar 150 menit seminggu, misalnya jalan cepat 30 menit sehari, 5 hari seminggu. Mulai dari sedikit, lalu tambah pelan-pelan.",
        "gerak"))
    return daftar

def prediksi(p):
    baris = buat_baris(p)
    prob = float(model.predict_proba(baris)[0, 1])
    tingkat = tingkat_dari(prob)
    return {
        "tingkat": tingkat,
        "dari_100": round(prob * 100, 1),
        "rata_rata_dari_100": round(meta["rata_rata"] * 100, 1),
        "ada_tidak_tahu": bool(baris.isna().to_numpy().any()),
        "faktor": faktor_penjelas(p, baris),
        "langkah_utama": LANGKAH[tingkat],
        "saran": saran_untuk(p, baris, tingkat),
        "simulasi": simulasi_bmi(p, prob),
    }



# ---------------------------------------------------------------
# Bagian server (FastAPI)
# ---------------------------------------------------------------
from typing import Literal, Union

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator


class TensiAngka(BaseModel):
    cara: Literal["angka"]
    sistolik: float = Field(ge=70, le=250)
    diastolik: float = Field(ge=40, le=150)

    @model_validator(mode="after")
    def atas_lebih_besar(self):
        if self.sistolik <= self.diastolik:
            raise ValueError("Angka atas harus lebih besar dari angka bawah.")
        return self


class TensiKategori(BaseModel):
    cara: Literal["kategori"]
    nilai: Literal["tinggi", "normal", "rendah", "tidak_tahu"]


class Isian(BaseModel):
    umur: float = Field(ge=20, le=100)
    jenis_kelamin: Literal["L", "P"]
    tinggi_cm: float = Field(ge=120, le=220)
    berat_kg: float = Field(ge=30, le=250)
    keluarga_diabetes: Literal["ya", "tidak", "tidak_tahu"]
    tensi: Union[TensiAngka, TensiKategori]


app = FastAPI()


@app.post("/api/predict")
def api_predict(isian: Isian):
    return prediksi(isian.model_dump())


PUBLIC_DIR = Path(__file__).parent.parent / "public"
if PUBLIC_DIR.exists():
    app.mount("/", StaticFiles(directory=PUBLIC_DIR, html=True), name="public")