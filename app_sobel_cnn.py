"""
Implementasi Gradien Sobel untuk Deteksi Tepi dan Pengaruhnya
terhadap Klasifikasi Citra Menggunakan CNN

Nama: Kristin Gitami | NIM: 2630305030018 | Kelas B | Kalkulus 1

Menjalankan (dari folder proyek):
    C:\\ve\\Scripts\\python.exe -m streamlit run app_sobel_cnn.py

Letakkan config.toml di dalam folder bernama .streamlit (tema terang).
"""

import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Sobel + CNN", page_icon="📐", layout="wide")

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html,body,.stApp,[class*="st-"],button,input,textarea{font-family:'Inter',sans-serif}
.stApp{background:#eef3fb;color:#0f2147}
section[data-testid="stSidebar"]{background:#d9167a}
section[data-testid="stSidebar"] *{color:#fff !important}
section[data-testid="stSidebar"] button{background:transparent !important;border:0 !important;justify-content:flex-start;font-weight:600;width:100%}
section[data-testid="stSidebar"] button:hover{background:rgba(255,255,255,.16) !important}
section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"],section[data-testid="stSidebar"] button[kind="primary"]{background:rgba(255,255,255,.28) !important}
[class*="st-key-kartu"]{background:#fff;border:1px solid #dde5f3;border-radius:14px;padding:16px}
.banner{background:linear-gradient(120deg,#fff 0%,#cfe0ff 100%);border:1px solid #dde5f3;border-radius:16px;padding:24px;margin-bottom:18px}
.banner h1{margin:0 0 6px;font-size:1.6rem;letter-spacing:-.02em;color:#0f2147}
.banner p{margin:0 0 12px;color:#5b6b8c;max-width:640px}
.kc{background:#fff;border:1px solid #dde5f3;border-radius:14px;padding:16px;margin-bottom:6px}
.kc h4{margin:0 0 4px;font-size:1rem}.kc p{margin:0 0 10px;color:#5b6b8c;font-size:.88rem}
.lb{display:inline-block;font-size:.7rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase;padding:3px 9px;border-radius:99px;margin-bottom:8px;color:var(--cc);background:color-mix(in srgb,var(--cc) 14%,transparent)}
.blue{--cc:#1d4ed8}.green{--cc:#0f8a5f}.purple{--cc:#7c3aed}.orange{--cc:#d9730d}.teal{--cc:#0e8ea0}
.pr{display:flex;align-items:center;gap:10px;font-size:.78rem;color:#5b6b8c;font-weight:600}
.bar{height:5px;background:#e3eaf7;border-radius:9px;overflow:hidden;flex:1}
.bar i{display:block;height:100%;background:var(--cc,#1d4ed8);border-radius:9px}
.tl{list-style:none;margin:0;padding:0 0 0 14px;border-left:2px solid #dde5f3}
.tl li{position:relative;padding:0 0 14px 18px}
.tl li::before{content:"";position:absolute;left:-22px;top:5px;width:12px;height:12px;border-radius:50%;background:var(--cc,#1d4ed8);border:2px solid #fff}
.tl b{display:block;font-size:.92rem}.tl span{font-size:.8rem;color:#5b6b8c}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)

KERNEL_GX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
KERNEL_GY = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
SKENARIO = ["Citra asli", "Citra tepi Sobel"]
KELAS = {
    "CIFAR-10 (ada kelas mobil)": ["pesawat", "mobil", "burung", "kucing", "rusa",
                                   "anjing", "katak", "kuda", "kapal", "truk"],
    "Fashion-MNIST": ["T-shirt", "Celana", "Pullover", "Dress", "Mantel",
                      "Sandal", "Kemeja", "Sneaker", "Tas", "Ankle boot"],
}
HALAMAN = [("Beranda", "🏠"), ("Dasar Teori", "📘"), ("Dataset & Praproses", "🗂️"),
           ("Operator Sobel", "🧮"), ("Kamera", "📷"), ("Latih & Uji CNN", "🧠"),
           ("Analisis Hasil", "📊")]
MODUL = [
    ("Dataset dan Praproses", "Langkah 1-2", "blue", "Dataset berlabel, ubah ukuran, grayscale.", "data", "Dataset & Praproses"),
    ("Operator Sobel", "Langkah 3", "green", "Hitung Gx, Gy, dan magnitudo gradien.", "sobel", "Operator Sobel"),
    ("Kamera", "Praktik", "orange", "Sobel dan beda dua foto dari kamera.", "kamera", "Kamera"),
    ("Latih dan Uji CNN", "Langkah 4-6", "purple", "Bandingkan citra asli dan citra tepi.", "cnn", "Latih & Uji CNN"),
    ("Analisis Hasil", "Langkah 7", "teal", "Evaluasi pengaruh deteksi tepi.", "analisis", "Analisis Hasil"),
]

ss = st.session_state
ss.setdefault("page", "Beranda")
ss.setdefault("log", [])
ss.setdefault("p", {"data": 0, "sobel": 0, "kamera": 0, "cnn": 0, "analisis": 0})
cfg = ss.setdefault("cfg", {"data": list(KELAS)[0], "ukuran": 32, "jumlah": 10000, "epoch": 8, "seed": 42})


def catat(teks):
    ss.log.insert(0, (time.time(), teks))
    del ss.log[6:]


def naik(kunci, nilai):
    if ss.p[kunci] < nilai:
        ss.p[kunci] = nilai


def pindah(nama):
    ss.page = nama


def kotak(nama):
    return st.container(border=True, key=f"kartu_{nama}")


def bar(p, warna="blue"):
    return f'<div class="pr {warna}"><div class="bar"><i style="width:{p}%"></i></div>{p}%</div>'


def waktu(t):
    m = int((time.time() - t) / 60)
    return "Baru saja" if m < 1 else f"{m} menit lalu"


# ----------------------------------------------------------------------
# Fungsi Sobel dan data
# ----------------------------------------------------------------------
def hitung_sobel(gray, haluskan=False):
    if haluskan:
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return gx, gy, np.sqrt(gx ** 2 + gy ** 2)


def ke_uint8(arr):
    m = arr.max()
    return (arr / m * 255).astype(np.uint8) if m > 0 else arr.astype(np.uint8)


def baca(file, lebar=480):
    bgr = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is not None and bgr.shape[1] > lebar:
        bgr = cv2.resize(bgr, (lebar, int(bgr.shape[0] * lebar / bgr.shape[1])))
    return bgr


@st.cache_data(show_spinner="Memuat dataset, mengubah ukuran, grayscale, dan menghitung Sobel ...")
def siapkan(nama, ukuran, n):
    import tensorflow as tf
    if nama.startswith("CIFAR"):
        (xtr, ytr), (xte, yte) = tf.keras.datasets.cifar10.load_data()
        xtr, ytr, yte = xtr[:n], ytr[:n].ravel(), yte.ravel()
        gray = lambda i: cv2.cvtColor(i, cv2.COLOR_RGB2GRAY)
    else:
        (xtr, ytr), (xte, yte) = tf.keras.datasets.fashion_mnist.load_data()
        xtr, ytr = xtr[:n], ytr[:n]
        gray = lambda i: i

    def proses(arr):
        out = []
        for i in arr:
            g = gray(i)
            if g.shape[0] != ukuran:
                g = cv2.resize(g, (ukuran, ukuran), interpolation=cv2.INTER_AREA)
            out.append(g)
        return np.array(out)

    xtr, xte = proses(xtr), proses(xte)
    tepi = lambda arr: np.array([ke_uint8(hitung_sobel(i)[2]) for i in arr])
    return xtr, ytr, xte, yte, tepi(xtr), tepi(xte)


def data():
    return siapkan(cfg["data"], cfg["ukuran"], cfg["jumlah"])


# ----------------------------------------------------------------------
# Sidebar: menu
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Kalkulus Citra")
    st.caption("Kristin Gitami | NIM 2630305030018 | Kelas B")
    for nama, ikon in HALAMAN:
        st.button(f"{ikon}  {nama}", key=f"nav_{nama}", on_click=pindah, args=(nama,),
                  type="primary" if ss.page == nama else "secondary")

nama_kelas = KELAS[cfg["data"]]


# ----------------------------------------------------------------------
# Halaman
# ----------------------------------------------------------------------
def hal_beranda():
    total = int(sum(ss.p.values()) / len(ss.p))
    st.markdown(
        '<div class="banner"><h1>Selamat datang 👋</h1><p>Apakah informasi tepi dari operator Sobel '
        'dapat memengaruhi kemampuan CNN dalam mengklasifikasikan citra? Kerjakan tiap langkah '
        'eksperimen dan pantau progresnya di sini.</p>'
        f'<div style="max-width:420px">{bar(total)}</div></div>', unsafe_allow_html=True)
    st.markdown("#### Langkah eksperimen")
    for baris in (MODUL[:3], MODUL[3:]):
        kolom = st.columns(3)
        for kol, (judul, label, warna, desk, kunci, hal) in zip(kolom, baris):
            with kol:
                st.markdown(f'<div class="kc {warna}"><span class="lb">{label}</span><h4>{judul}</h4>'
                            f'<p>{desk}</p>{bar(ss.p[kunci], warna)}</div>', unsafe_allow_html=True)
                st.button("Buka", key=f"buka_{kunci}", on_click=pindah, args=(hal,))
    kiri, kanan = st.columns([2, 1])
    with kiri:
        st.markdown("#### Notifikasi")
        item = "".join(f'<li style="--cc:#0f8a5f"><b>{t}</b><span>{waktu(w)}</span></li>' for w, t in ss.log)
        item += ('<li style="--cc:#1d4ed8"><b>Menu Kamera tersedia: Sobel dan beda dua foto</b><span>Fitur baru</span></li>'
                 '<li style="--cc:#7c3aed"><b>Latih CNN lalu buka Analisis Hasil</b><span>Pengingat</span></li>')
        with kotak("notif"):
            st.markdown(f'<ul class="tl">{item}</ul>', unsafe_allow_html=True)
    with kanan:
        st.markdown("#### Rumus kunci")
        with kotak("rumus"):
            st.latex(r"|G| = \sqrt{G_x^2 + G_y^2}")
            st.latex(r"\theta_{baru} = \theta_{lama} - \alpha \nabla J(\theta)")


def hal_teori():
    with kotak("teori"):
        st.subheader("Dasar teori")
        st.write("Gradien menunjukkan perubahan intensitas piksel pada arah horizontal dan vertikal. "
                 "Kernel Sobel mengaproksimasi turunan arah x dan y melalui konvolusi.")
        st.latex(r"\nabla I = \left(\frac{\partial I}{\partial x}, \frac{\partial I}{\partial y}\right),\quad "
                 r"|G| = \sqrt{G_x^2 + G_y^2},\quad \theta = \arctan\frac{G_y}{G_x}")
        a, b = st.columns(2)
        a.write("Kernel Gx"); a.dataframe(pd.DataFrame(KERNEL_GX), hide_index=True)
        b.write("Kernel Gy"); b.dataframe(pd.DataFrame(KERNEL_GY), hide_index=True)
        st.write("CNN belajar lewat **Loss → Backpropagation → Gradient Descent**: gradien fungsi loss "
                 "dipakai untuk memperbarui bobot agar kesalahan berkurang.")
        st.latex(r"\theta_{baru} = \theta_{lama} - \alpha\,\nabla J(\theta)")
        st.markdown(r"**Simulasi** untuk $J(\theta) = (\theta - 3)^2 + 1$, $\nabla J = 2(\theta - 3)$")
        c1, c2, c3 = st.columns(3)
        th = c1.slider("θ awal", -5.0, 10.0, 8.0)
        al = c2.slider("Learning rate α", 0.05, 1.1, 0.2, step=0.05)
        n = c3.slider("Langkah", 1, 30, 12)
        jalur = [th]
        for _ in range(n):
            th = th - al * 2 * (th - 3)
            jalur.append(th)
        jalur = np.array(jalur)
        fig, ax = plt.subplots(figsize=(6, 3))
        xs = np.linspace(-6, 11, 200)
        ax.plot(xs, (xs - 3) ** 2 + 1)
        ok = np.abs(jalur) < 50
        ax.plot(jalur[ok], (jalur[ok] - 3) ** 2 + 1, "o-", color="tab:red")
        ax.set_xlabel("θ"); ax.set_ylabel("J"); ax.grid(alpha=0.3)
        st.pyplot(fig)
        st.write(f"θ akhir = **{jalur[-1]:.4f}** (minimum sebenarnya θ = 3)." if abs(jalur[-1]) < 50
                 else "**Divergen:** α terlalu besar sehingga θ menjauh dari minimum.")


def hal_data():
    with kotak("data"):
        st.subheader("Langkah 1-2: dataset, ukuran, dan grayscale")
        a, b, c = st.columns(3)
        cfg["data"] = a.selectbox("Dataset citra berlabel", list(KELAS), index=list(KELAS).index(cfg["data"]))
        cfg["ukuran"] = b.select_slider("Ukuran citra (piksel)", [16, 28, 32, 48, 64], value=cfg["ukuran"])
        cfg["jumlah"] = c.select_slider("Jumlah data latih", [5000, 10000, 20000, 50000], value=cfg["jumlah"])
        xtr, ytr, xte, yte, _, _ = data()
        st.write(f"Data latih **{len(xtr)}** | data uji **{len(xte)}** | tiap citra "
                 f"**{cfg['ukuran']} x {cfg['ukuran']}** grayscale.")
        kolom = st.columns(10)
        for k in range(10):
            kolom[k].image(xtr[int(np.where(ytr == k)[0][0])], caption=KELAS[cfg["data"]][k], width=90, clamp=True)
        if ss.p["data"] < 100:
            catat("Menyiapkan dataset dan praproses")
        naik("data", 100)


def hal_sobel():
    with kotak("sobel"):
        st.subheader("Langkah 3: operator Sobel")
        sumber = st.radio("Sumber gambar", ["Contoh dari dataset", "Unggah foto (misalnya mobil)"], horizontal=True)
        gray = None
        if sumber.startswith("Unggah"):
            f = st.file_uploader("Gambar", type=["jpg", "jpeg", "png", "bmp"])
            if f:
                bgr = baca(f)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr is not None else None
        else:
            xtr, ytr, *_ = data()
            pilih = st.selectbox("Kelas", range(10), format_func=lambda k: nama_kelas[k], index=1)
            gray = xtr[int(np.where(ytr == pilih)[0][st.slider("Contoh ke-", 0, 20, 0)])]
        if gray is None:
            st.info("Belum ada gambar.")
            return
        a, b = st.columns(2)
        ambang = a.slider("Ambang tepi biner", 0, 255, 60)
        halus = b.checkbox("Haluskan dulu (Gaussian 3x3)", value=gray.shape[0] > 64)
        gx, gy, mag = hitung_sobel(gray, halus)
        m8 = ke_uint8(mag)
        kol = st.columns(5)
        for k, (img, cap) in zip(kol, [(gray, "Grayscale"), (ke_uint8(np.abs(gx)), "Gx"),
                                       (ke_uint8(np.abs(gy)), "Gy"), (m8, "Magnitudo |G|"),
                                       ((m8 >= ambang).astype(np.uint8) * 255, f"Tepi biner ({ambang})")]):
            k.image(img, caption=cap, width=240, clamp=True)
        h, w = gray.shape
        p1, p2 = st.columns(2)
        x = p1.slider("Posisi x", 1, w - 2, w // 2)
        y = p2.slider("Posisi y", 1, h - 2, h // 2)
        blok = gray[y - 1:y + 2, x - 1:x + 2].astype(float)
        sx, sy = float((blok * KERNEL_GX).sum()), float((blok * KERNEL_GY).sum())
        t1, t2 = st.columns(2)
        t1.dataframe(pd.DataFrame(blok.astype(int)), hide_index=True)
        t2.markdown(f"- Gx = {sx:.1f}\n- Gy = {sy:.1f}\n- |G| = √({sx:.1f}² + {sy:.1f}²) = **{np.hypot(sx, sy):.1f}**\n"
                    f"- θ = {np.degrees(np.arctan2(sy, sx)):.1f}°")
        if st.button("Catat sebagai latihan"):
            naik("sobel", min(100, ss.p["sobel"] + 34))
            catat("Mencatat latihan perhitungan Sobel")
            st.success(f"Tercatat. Progres Sobel: {ss.p['sobel']}%")


def hal_kamera():
    with kotak("kamera"):
        st.subheader("Kamera: Sobel dan beda dua foto")
        a, b = st.columns(2)
        mode = a.radio("Mode", ["Tepi Sobel", "Beda dua foto"], horizontal=True)
        sumber = b.radio("Sumber", ["Kamera", "Unggah file"], horizontal=True)

        def ambil(label, kunci):
            if sumber == "Kamera":
                return st.camera_input(label, key=kunci)
            return st.file_uploader(label, type=["jpg", "jpeg", "png", "bmp"], key=kunci)

        if mode == "Tepi Sobel":
            f = ambil("Ambil foto", "k1")
            if f:
                bgr = baca(f)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                gx, gy, mag = hitung_sobel(gray, True)
                m8 = ke_uint8(mag)
                k = st.columns(3)
                k[0].image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="Foto")
                k[1].image(m8, caption="Magnitudo |G|")
                k[2].image((m8 >= 60).astype(np.uint8) * 255, caption="Tepi biner")
                st.write(f"Rata-rata |G| = **{mag.mean():.1f}**")
                if ss.p["kamera"] < 100:
                    catat("Memproses foto dengan Sobel dari kamera")
                naik("kamera", 100)
        else:
            f1 = ambil("Foto 1 (referensi)", "k2")
            f2 = ambil("Foto 2", "k3")
            ambang = st.slider("Ambang perubahan", 5, 100, 30)
            if f1 and f2:
                b1, b2 = baca(f1), baca(f2)
                b2 = cv2.resize(b2, (b1.shape[1], b1.shape[0]))
                g1, g2 = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY).astype(int) for i in (b1, b2))
                d = np.abs(g1 - g2)
                k = st.columns(4)
                k[0].image(cv2.cvtColor(b1, cv2.COLOR_BGR2RGB), caption="Foto 1")
                k[1].image(cv2.cvtColor(b2, cv2.COLOR_BGR2RGB), caption="Foto 2")
                k[2].image(np.clip(d * 3, 0, 255).astype(np.uint8), caption="Peta beda |I2 − I1|")
                k[3].image(((d > ambang) * 255).astype(np.uint8), caption=f"Piksel berubah (> {ambang})")
                st.write(f"Rata-rata beda = **{d.mean():.1f}** | piksel berubah = **{(d > ambang).mean() * 100:.1f}%**")
                if ss.p["kamera"] < 100:
                    catat("Menghitung beda dua foto dari kamera")
                naik("kamera", 100)


def hal_cnn():
    with kotak("cnn"):
        st.subheader("Langkah 4-6: dua dataset, latih CNN, dan uji")
        a, b = st.columns(2)
        cfg["epoch"] = a.slider("Epoch", 3, 20, cfg["epoch"])
        cfg["seed"] = int(b.number_input("Seed acak", 0, 9999, cfg["seed"]))
        xtr, ytr, xte, yte, xtr_t, xte_t = data()
        naik("cnn", 50)
        st.write("Dataset 1 berisi citra grayscale asli, dataset 2 berisi citra tepi Sobel. "
                 "Arsitektur dan seed sama untuk keduanya: Conv(32) → MaxPool → Conv(64) → MaxPool → "
                 "Flatten → Dropout → Dense(64) → Dense(10). Loss: sparse categorical crossentropy, optimizer Adam.")
        kol = st.columns(8)
        for i in range(4):
            kol[i].image(xte[i], caption=f"Asli: {nama_kelas[int(yte[i])]}", width=100, clamp=True)
            kol[i + 4].image(xte_t[i], caption="Tepi Sobel", width=100, clamp=True)

        if st.button("Latih dan uji kedua model", type="primary"):
            import tensorflow as tf
            from tensorflow.keras import layers, models
            prep = lambda a_: (a_.astype("float32") / 255.0)[..., None]
            os.makedirs("hasil", exist_ok=True)
            epoch = cfg["epoch"]
            h = {"metrik": {}, "riwayat": {}, "acc_kelas": {}, "kelas": nama_kelas,
                 "config": f"{cfg['data']}, {cfg['ukuran']}x{cfg['ukuran']}, {len(xtr)} data latih, "
                           f"{epoch} epoch, seed {cfg['seed']}"}
            for nama, (xa, xb) in zip(SKENARIO, [(xtr, xte), (xtr_t, xte_t)]):
                xa, xb = prep(xa), prep(xb)
                tf.keras.utils.set_random_seed(cfg["seed"])
                model = models.Sequential([
                    layers.Input(shape=xa.shape[1:]),
                    layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
                    layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
                    layers.Flatten(), layers.Dropout(0.3),
                    layers.Dense(64, activation="relu"), layers.Dense(10, activation="softmax")])
                model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
                bar_ = st.progress(0.0, text=f"Melatih: {nama}")

                class Maju(tf.keras.callbacks.Callback):
                    def on_epoch_end(self, ep, logs=None):
                        bar_.progress((ep + 1) / epoch, text=f"{nama}: epoch {ep + 1}/{epoch}")

                r = model.fit(xa, ytr, epochs=epoch, batch_size=128, validation_split=0.1,
                              verbose=0, callbacks=[Maju()])
                loss, acc = model.evaluate(xb, yte, verbose=0)
                pred = model.predict(xb, verbose=0).argmax(1)
                h["metrik"][nama] = (float(loss), float(acc))
                h["riwayat"][nama] = r.history
                h["acc_kelas"][nama] = [float((pred[yte == k] == k).mean()) for k in range(10)]
                model.save(os.path.join("hasil", f"model_{nama.replace(' ', '_')}.keras"))
                bar_.empty()
            ss["hasil"] = h
            naik("cnn", 100)
            catat("Melatih dan menguji kedua model CNN")
        h = ss.get("hasil")
        if h:
            m = st.columns(2)
            for kol_, nama in zip(m, SKENARIO):
                kol_.metric(nama, f"Akurasi {h['metrik'][nama][1]:.4f}", f"Loss {h['metrik'][nama][0]:.4f}",
                            delta_color="off")
            st.caption(f"Konfigurasi: {h['config']}. Model tersimpan di folder 'hasil/'.")


def hal_analisis():
    with kotak("analisis"):
        st.subheader("Langkah 7: analisis hasil")
        h = ss.get("hasil")
        if not h:
            st.info("Belum ada hasil. Latih model di menu Latih & Uji CNN terlebih dahulu.")
            return
        naik("analisis", 100)
        (la, aa), (lt, at) = h["metrik"]["Citra asli"], h["metrik"]["Citra tepi Sobel"]
        tabel = pd.DataFrame({"Skenario": SKENARIO, "Akurasi uji": [round(aa, 4), round(at, 4)],
                              "Loss uji": [round(la, 4), round(lt, 4)]})
        st.dataframe(tabel, hide_index=True)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        for nama, r in h["riwayat"].items():
            ax[0].plot(r["val_accuracy"], marker="o", label=nama)
            ax[1].plot(r["val_loss"], marker="o", label=nama)
        ax[0].set_title("Akurasi validasi"); ax[1].set_title("Loss validasi")
        for s in ax:
            s.set_xlabel("Epoch"); s.grid(alpha=0.3); s.legend()
        st.pyplot(fig)
        fig2, ax2 = plt.subplots(figsize=(10, 3.4))
        pos = np.arange(10)
        ax2.bar(pos - 0.19, h["acc_kelas"]["Citra asli"], 0.38, label="Citra asli")
        ax2.bar(pos + 0.19, h["acc_kelas"]["Citra tepi Sobel"], 0.38, label="Citra tepi Sobel")
        ax2.set_xticks(pos); ax2.set_xticklabels(h["kelas"], rotation=30)
        ax2.set_ylabel("Akurasi per kelas"); ax2.legend(); ax2.grid(alpha=0.3, axis="y")
        st.pyplot(fig2)
        sel = (at - aa) * 100
        arah = "meningkatkan" if sel > 0.5 else "menurunkan" if sel < -0.5 else "tidak mengubah secara berarti"
        beda = np.array(h["acc_kelas"]["Citra tepi Sobel"]) - np.array(h["acc_kelas"]["Citra asli"])
        naik_, turun = int(beda.argmax()), int(beda.argmin())
        st.markdown(f"""
**Kesimpulan ({h['config']})**

1. Akurasi uji citra asli **{aa:.4f}** dan citra tepi Sobel **{at:.4f}**, selisih **{sel:+.2f} poin persentase**;
   loss uji {la:.4f} dan {lt:.4f}. Pada konfigurasi ini, informasi tepi Sobel **{arah}** akurasi.
2. Perubahan per kelas terbesar naik pada **{h['kelas'][naik_]}** ({beda[naik_] * 100:+.1f} poin) dan turun pada
   **{h['kelas'][turun]}** ({beda[turun] * 100:+.1f} poin).
3. Sejalan dengan rumusan masalah, pengaruh tepi **tidak selalu berupa peningkatan akurasi**.

**Kemungkinan penjelasan (perlu diuji lebih lanjut):** Sobel membuang informasi intensitas dan tekstur halus,
dan lapisan konvolusi pertama CNN sudah bisa mempelajari filter mirip tepi lewat backpropagation.

**Keterbatasan:** satu kali pelatihan dengan seed {h['config'].split('seed ')[-1]}; selisih kecil belum tentu bermakna.
Ulangi dengan beberapa seed untuk kesimpulan yang lebih kuat.""")
        st.download_button("Unduh tabel hasil (CSV)", tabel.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_perbandingan.csv", mime="text/csv")


{"Beranda": hal_beranda, "Dasar Teori": hal_teori, "Dataset & Praproses": hal_data,
 "Operator Sobel": hal_sobel, "Kamera": hal_kamera, "Latih & Uji CNN": hal_cnn,
 "Analisis Hasil": hal_analisis}[ss.page]()
