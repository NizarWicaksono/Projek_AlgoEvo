# Optimasi Rute Distribusi Logistik Perkotaan Menggunakan Hybrid ACO–GA

Proyek ini merupakan implementasi algoritma evolusi hibrida **Hybrid Ant Colony Optimization – Genetic Algorithm (Hybrid ACO–GA)** berbasis pendekatan *External Hybrid* sekuensial (*pipeline*) untuk menyelesaikan permasalahan optimasi rute distribusi logistik perkotaan yang dimodelkan sebagai *Symmetric Closed Travelling Salesman Problem* (*Closed TSP*).

Pada arsitektur ini, **Ant Colony Optimization (ACO)** dijalankan pada **Fase 1** untuk mengonstruksi himpunan rute elit berkualitas tinggi berbasis informasi visibilitas jarak lokal ($\eta_{ij}$) dan feromon. Himpunan rute terbaik ACO tersebut kemudian dipetakan sebagai populasi awal (*population seeding*) pada **Fase 2** menggunakan **Genetic Algorithm (GA)** dengan *PMX Crossover* dan *Inversion Mutation* untuk menyempurnakan rute sekaligus menekan kebutuhan jumlah generasi konvergensi.

---

## Fitur Utama

* **Komparasi Tiga Algoritma:** Mendukung eksekusi dan perbandingan langsung antara **GA Tunggal**, **ACO Tunggal**, dan **Hybrid ACO–GA** (serta mode eksekusi masing-masing algoritma secara terpisah).
* **Dukungan Dataset Benchmark TSPLIB:** Menggunakan dataset standar publik TSPLIB (`eil51`, `berlin52`, dan `eil76` bertipe `EUC_2D` sebagai dataset evaluasi utama, serta dukungan dataset tambahan untuk eksplorasi visualisasi).
* **Pemilihan Titik Depot Dinamis:** Pengguna dapat menentukan titik awal/akhir distribusi (*Depot*) melalui *dropdown* maupun klik langsung pada simpul di peta 2D tanpa perlu menjalankan ulang optimasi.
* **Visualisasi Rute 2D & Animasi Jalur Interaktif:** Dilengkapi peta rute interaktif berbasis *Plotly* (mendukung *hover* dan *zoom*) serta animasi penelusuran jalur kendaraan langkah demi langkah (*Play/Pause* dan *slider*).
* **Analisis Performa & Kurva Konvergensi:** Menampilkan tabel ringkasan metrik (*Best Distance*, *Average Distance*, *Convergence Iteration/Generation*, *Average Execution Time*), persentase *Refinement Gain* Fase 2 GA terhadap Fase 1 ACO, serta grafik kurva konvergensi rata-rata.
* **Eksperimen Reproduksibel:** Mendukung pengaturan jumlah percobaan independen (*Runs*), *Random Seed*, serta parameter lanjutan (jumlah generasi/iterasi dan jumlah rute elit $K$).

---

## Struktur Proyek

```text
├── app.py               # Antarmuka web interaktif (Streamlit & Plotly)
├── algorithms.py        # Implementasi GA Tunggal, ACO Tunggal, dan Hybrid ACO–GA
├── tsplib_utils.py      # Pembaca file .tsp, matriks jarak, dan rotasi titik depot
├── requirements.txt     # Daftar pustaka Python yang dibutuhkan
├── data_tsplib/         # Folder penyimpanan dataset .tsp (opsional/otomatis terunduh)
└── README.md            # Dokumentasi proyek
```

---

## Cara Menjalankan Program di Lokal

### 1. Prasyarat
Pastikan di komputer Anda sudah terpasang:
* **Python 3.10** atau versi yang lebih baru ([unduh di sini](https://www.python.org/downloads/)).
* **Git** (opsional, jika ingin melakukan *clone* repositori).

### 2. Clone Repositori
Buka terminal / Command Prompt, lalu jalankan perintah berikut (ganti `<URL_REPOSITORI_ANDA>` dengan tautan GitHub Anda):

```bash
git clone <URL_REPOSITORI_ANDA>
cd <NAMA_FOLDER_REPOSITORI>
```

### 3. Buat dan Aktifkan Virtual Environment (Disarankan)
Membuat *virtual environment* bertujuan agar instalasi *library* proyek ini terisolasi dan tidak bentrok dengan proyek Python lain.

**Windows (Command Prompt / PowerShell):**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Instalasi Library
Jika repositori sudah memiliki file `requirements.txt`, jalankan:

```bash
pip install -r requirements.txt
```

Atau Anda dapat menginstal pustaka yang dibutuhkan secara manual dengan perintah:

```bash
pip install numpy pandas streamlit plotly
```

### 5. Jalankan Aplikasi Web
Setelah seluruh *library* terpasang, jalankan aplikasi Streamlit dengan perintah:

```bash
streamlit run app.py
```

Aplikasi akan otomatis terbuka di *browser* pada alamat lokal (biasanya `http://localhost:8501`).

---

## Pengaturan Parameter Bawaan (*Default*)

| Algoritma / Fase | Parameter Utama | Nilai Bawaan |
| :--- | :--- | :--- |
| **GA Tunggal** | Populasi ($N_{\text{pop}}$), Generasi ($G_{\max}$), *Crossover* (PMX), Mutasi (*Swap*) | `100`, `1000`, `0.80`, `0.05` |
| **ACO Tunggal** | Semut ($m$), Iterasi ($T_{\max}$), $\alpha$, $\beta$, $\rho$ | `50`, `200`, `1.0`, `3.0`, `0.30` |
| **Hybrid ACO–GA** | Fase 1 ACO ($T_{\max}$), Rute Elit ($K$), Fase 2 GA ($G_{\max}$), Mutasi (*Inversion*) | `100`, `5`, `150`, `0.20` |

---

## Tim Pengembang

**Kelompok 3 — Program Studi Informatika, Fakultas Ilmu Komputer, Universitas Jember (2026)**

* **Yurissandy Al Aham Pratama** (242410103083)
* **Muhammad Nizar Wicaksono** (242410103066)
* **Nasrulloh Tri Ramadhani** (242410103054)
* **Muhammad Salman Ghiffary H.** (242410103023)