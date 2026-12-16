"""Halaman-halaman aplikasi Streamlit."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

import segmentation as seg

# ====== EDIT BAGIAN INI ======
JUDUL = "Segmentasi Dataset Wholesale Customer"
MATKUL = "Tugas Machine Learning"
# =============================

COLORS = ["#2563eb", "#f59e0b", "#10b981"]
CSS = """
<style>
.banner{background:linear-gradient(120deg,#1d4ed8,#0891b2);color:#fff;padding:2.2rem 2.4rem;border-radius:22px;margin-bottom:.8rem}
.banner h1{color:#fff;margin:0 0 .6rem 0;padding:0;font-size:2.4rem}
.banner p{color:#e0f2fe;margin:0;font-size:1.05rem}
.card{background:rgba(128,128,128,.08);border:1px solid rgba(128,128,128,.25);border-left:5px solid #2563eb;
    border-radius:14px;padding:1rem 1.2rem;height:100%}
.card .lbl{font-size:.85rem;opacity:.75}.card .val{font-size:2rem;font-weight:600;line-height:1.3}
.card .sub{font-size:.8rem;opacity:.7}
.card h4{margin:0 0 .4rem 0;font-size:1.05rem}.card p{margin:0;font-size:.9rem;opacity:.85}
.tag{font-size:.72rem;letter-spacing:.08em;font-weight:700;opacity:.7;text-transform:uppercase}
.team-card{background:rgba(128,128,128,.05);border:1px solid rgba(128,128,128,.22);border-radius:12px;padding:1rem 1.2rem;height:100%}
.team-card .nama{font-weight:700;font-size:1rem;margin-bottom:.35rem}
.team-card .nim{font-size:.85rem;opacity:.65}
.note{background:rgba(37,99,235,.10);border-left:5px solid #2563eb;border-radius:12px;padding:1rem 1.2rem;margin:.8rem 0}
.warn{background:rgba(245,158,11,.14);border-left:5px solid #f59e0b;border-radius:12px;padding:.8rem 1.2rem;margin:.8rem 0}
</style>
"""


def card(lbl, val, sub=""):
    return f'<div class="card"><div class="lbl">{lbl}</div><div class="val">{val}</div><div class="sub">{sub}</div></div>'


def info(title, body):
    return f'<div class="card"><div class="tag">{title}</div><p style="margin-top:.4rem">{body}</p></div>'


def cols_html(items):
    for col, html in zip(st.columns(len(items)), items):
        col.markdown(html, unsafe_allow_html=True)


# ---------- cache ----------
@st.cache_data
def get_df():
    return seg.load_data()


@st.cache_data
def get_variants():
    return seg.transform_variants(get_df()[seg.SPEND])


@st.cache_data
def get_eval():
    return seg.evaluate(get_variants()["Box-Cox"].values)


@st.cache_resource
def get_model():
    return seg.train_final(get_df())


def skew_df():
    v = get_variants()
    raw = get_df()[seg.SPEND].skew()
    t = pd.DataFrame({"Data asli": raw})
    for k in ["Log", "Box-Cox", "Yeo-Johnson"]:
        t[k] = v[k].skew()
    return t


def metrics_k3():
    e = get_eval()
    return e[e.k == seg.K_FINAL].set_index("Algoritma")


# ---------- halaman ----------
def beranda():
    df = get_df()
    sk, e = skew_df(), metrics_k3()
    st.markdown(f"""<div class="banner"><h1>{JUDUL}</h1>
    <p>Segmentasi 440 pelanggan grosir berdasarkan pola belanja dengan metodologi CRISP-DM:
    transformasi Box-Cox, perbandingan K-Means, Hierarchical (Ward), dan GMM.</p></div>""", unsafe_allow_html=True)
    
    cols_html([
        card("Pelanggan", f"{len(df)}", "baris data"),
        card("Fitur", f"{df.shape[1]}", "6 belanja, Channel, Region"),
        card("Missing value", f"{int(df.isna().sum().sum())}", f"duplikat: {int(df.duplicated().sum())}"),
        card("Segmen akhir", f"k = {seg.K_FINAL}", "K-Means + Box-Cox"),
    ])
    st.markdown('<div class="note"><div class="tag">Masalah utama</div>Pengeluaran pelanggan sangat bervariasi dan '
                'belum tersegmentasi, sehingga strategi pemasaran sulit dibuat dan pengelompokan manual memakan waktu. '
                'Clustering mengelompokkan pelanggan dengan pola belanja serupa secara otomatis.</div>',
                unsafe_allow_html=True)
    st.subheader("Alur website (CRISP-DM)")
    steps = [
        ("1. Business Understanding", "Masalah, tujuan, dan manfaat segmentasi."),
        ("2. Data Understanding", "Struktur data, missing value, duplikat, dan outlier (IQR)."),
        ("3. Data Preparation", "Perbandingan scaler serta mitigasi data menceng: Log, Box-Cox, Yeo-Johnson."),
        ("4. Modeling", "K-Means, Hierarchical (Ward), GMM dan pemilihan k."),
        ("5. Evaluation", "Silhouette Score dan Davies-Bouldin Index."),
        ("6. Deployment", "Profiling klaster dan prediksi pelanggan baru."),
    ]
    for row in (steps[:3], steps[3:]):
        cols_html([info(a, b) for a, b in row])
        st.write("")
    st.subheader("Hasil utama (pada k = 3)")
    best_s, best_d = e["Silhouette"].idxmax(), e["Davies-Bouldin"].idxmin()
    cols_html([
        card("Silhouette K-Means (k=3)", f"{e.loc['K-Means','Silhouette']:.3f}", f"terbaik di k=3: {best_s}"),
        card("Davies-Bouldin Ward (k=3)", f"{e.loc['Hierarchical (Ward)','Davies-Bouldin']:.3f}",
             f"terbaik di k=3 (terendah): {best_d}"),
        card("Rata-rata |skewness|", f"{sk['Box-Cox'].abs().mean():.3f}",
             f"turun dari {sk['Data asli'].abs().mean():.2f} (data asli)"),
    ])
    st.markdown('<div class="warn">Proyek ini bersifat akademik. Segmentasi adalah alat bantu eksplorasi pemasaran, '
                'bukan kebenaran mutlak.</div>', unsafe_allow_html=True)

    # --- Bagian Anggota Kelompok & Identitas Akademik ---
    st.divider()
    st.subheader("Anggota Kelompok 1")
    anggota = [
        ("Aqmal Ramadhan", "NIM 241011402984"),
        ("Muhammad Gathan Anugrah", "NIM 241011400867"),
        ("Muhammad Rangga Nur Pratama", "NIM 241011400911"),
    ]
    cols_html([
        f'<div class="team-card"><div class="nama">{nama}</div><div class="nim">{nim}</div></div>'
        for nama, nim in anggota
    ])
    st.markdown("Dosen pengampu: **Farizi Ilham, S.Kom., M.Kom.**")
    st.caption("Program Studi Informatika, Fakultas Ilmu Komputer, Universitas Pamulang")

def bisnis():
    st.title("1. Business Understanding")
    st.caption("Pemahaman bisnis")
    cols_html([
        info("Masalah", "Pengeluaran pelanggan sangat bervariasi dan tidak tersegmentasi. Pengelompokan "
             "manual membutuhkan waktu."),
        info("Tujuan", "Mengelompokkan pelanggan grosir berdasarkan kemiripan pola pembelian untuk "
             "meningkatkan strategi pemasaran."),
        info("Manfaat", "Promo, stok, dan layanan dapat disesuaikan per segmen, serta pelanggan baru "
             "dapat langsung dikelompokkan."),
    ])
    st.markdown("**Pertanyaan utama:** algoritma dan jumlah klaster mana yang menghasilkan segmen pelanggan paling "
                "terpisah dan mudah ditafsirkan secara bisnis?")


def data_understanding():
    df = get_df()
    st.title("2. Data Understanding")
    st.caption("Wholesale Customers, UCI Machine Learning Repository")
    t1, t2, t3, t4, t5 = st.tabs(["Struktur fitur", "Data mentah", "Kualitas data", "Outlier (IQR)", "Distribusi"])
    with t1:
        desc = pd.DataFrame({
            "Fitur": df.columns,
            "Tipe": ["Kategorikal"] * 2 + ["Numerik"] * 6,
            "Keterangan": [
                "Saluran pelanggan: 1 = Horeca (hotel/restoran/kafe), 2 = Retail",
                "Wilayah: 1 = Lisbon, 2 = Oporto, 3 = Lainnya",
                "Belanja tahunan produk segar", "Belanja produk susu", "Belanja bahan pokok",
                "Belanja produk beku", "Belanja deterjen dan produk kertas",
                "Belanja makanan delikatesen",
            ],
        })
        st.dataframe(desc, hide_index=True, width="stretch")
        st.info("Clustering memakai 6 fitur belanja. Channel dan Region tidak dipakai untuk membentuk klaster, "
                "tetapi dipakai untuk menafsirkan hasilnya.")
    with t2:
        st.dataframe(df, width="stretch", height=380)
        st.dataframe(df.describe().T.round(1), width="stretch")
    with t3:
        a, b = st.columns(2)
        a.metric("Missing value", int(df.isna().sum().sum()))
        b.metric("Baris duplikat", int(df.duplicated().sum()))
        st.dataframe(pd.DataFrame({"Missing": df.isna().sum(), "Tipe": df.dtypes.astype(str)}), width="stretch")
    with t4:
        o = seg.iqr_outliers(df, seg.SPEND)
        st.dataframe(o.round(1), hide_index=True, width="stretch")
        st.markdown(f"Outlier terbanyak ada pada **{o.loc[o['Jumlah outlier'].idxmax(),'Fitur']}** "
                    f"({int(o['Jumlah outlier'].max())} baris). Outlier ini pelanggan bernilai besar yang sah, "
                    "bukan kesalahan data, sehingga tidak dihapus dan diatasi dengan transformasi.")
        st.plotly_chart(px.box(df[seg.SPEND], title="Boxplot fitur belanja"), width="stretch")
    with t5:
        c = st.selectbox("Pilih fitur", seg.SPEND)
        st.plotly_chart(px.histogram(df, x=c, nbins=40, title=f"Distribusi {c} (skewness {df[c].skew():.2f})"),
                        width="stretch")


def preparation():
    st.title("3. Data Preparation")
    st.caption("Perbandingan scaling serta mitigasi data menceng: Log, Box-Cox, Yeo-Johnson")
    df_spend = get_df()[seg.SPEND]
    sk, v = skew_df(), get_variants()
    mean_abs = sk.abs().mean().sort_values()
    best = mean_abs.index[0]

    st.subheader("A. Perbandingan Scaler (Data Asli vs StandardScaler vs RobustScaler)")
    col_sc = st.selectbox("Pilih fitur untuk perbandingan scaler", seg.SPEND, index=0, key="scaler_col")
    sc_summary, std_df, rob_df = seg.scaler_comparison(df_spend, col_sc)
    st.dataframe(sc_summary.round(3), width="stretch")
    box_sc = pd.DataFrame({
        "Asli (Raw)": df_spend[col_sc],
        "StandardScaler": std_df[col_sc],
        "RobustScaler": rob_df[col_sc],
    })
    st.plotly_chart(px.box(box_sc, title=f"Perbandingan Boxplot Scaler pada Fitur '{col_sc}'"), width="stretch")

    st.subheader("B. Mitigasi Kemencengan (Skewness)")
    st.markdown("Data belanja sangat menceng ke kanan, sehingga penskalaan linier saja belum menormalkan distribusi. "
                "Tiga transformasi dibandingkan berdasarkan nilai skewness (target mendekati 0).")
    st.dataframe(sk.round(3), width="stretch")
    cm = pd.DataFrame({"Rata-rata |skewness|": mean_abs}).reset_index().rename(columns={"index": "Metode"})
    st.plotly_chart(px.bar(cm, x="Metode", y="Rata-rata |skewness|", text_auto=".3f",
                        title="Rata-rata |skewness| per metode"), width="stretch")
    st.success(f"Skewness terendah: **{best}** ({mean_abs.iloc[0]:.3f}). Box-Cox dipakai untuk pemodelan karena "
               "hasilnya setara Yeo-Johnson dan jauh lebih simetris daripada Log. Syaratnya, semua nilai harus > 0 "
               "(terpenuhi pada data ini).")
    c = st.selectbox("Bandingkan distribusi fitur sebelum & sesudah Box-Cox", seg.SPEND, key="skew_col")
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(get_df(), x=c, nbins=40, title=f"Sebelum (Skew: {get_df()[c].skew():.2f})"),
                    width="stretch")
    b.plotly_chart(px.histogram(v["Box-Cox"], x=c, nbins=40, title=f"Sesudah Box-Cox (Skew: {v['Box-Cox'][c].skew():.2f})"),
                    width="stretch")


def modeling():
    st.title("4. Modeling")
    st.caption("Eksperimen 3 algoritma pada data hasil Box-Cox")
    ev, m = get_eval(), get_model()
    cols_html([
        info("K-Means", "Partisi berbasis centroid, cepat dan mudah ditafsirkan."),
        info("Hierarchical (Ward)", "Menggabungkan titik secara bertahap, meminimalkan kenaikan varians."),
        info("GMM", "Model campuran Gaussian dengan keanggotaan probabilistik."),
    ])
    st.subheader("Memilih jumlah klaster (k = 2 sampai 8)")
    a, b = st.columns(2)
    a.plotly_chart(px.line(ev, x="k", y="Silhouette", color="Algoritma", markers=True,
                        title="Silhouette (makin tinggi makin baik)"), width="stretch")
    b.plotly_chart(px.line(ev, x="k", y="Davies-Bouldin", color="Algoritma", markers=True,
                        title="Davies-Bouldin (makin rendah makin baik)"), width="stretch")
    st.markdown(f"Dipilih **k = {seg.K_FINAL}**: jumlah segmen yang masih ringkas dan dapat ditindaklanjuti "
                "secara bisnis, dengan metrik yang kompetitif.")
    st.subheader("Visualisasi klaster (proyeksi PCA 2D)")
    algo = st.selectbox("Algoritma", seg.ALGOS)
    lab = seg.fit_labels(algo, m.Z, seg.K_FINAL)
    p = PCA(2, random_state=seg.SEED).fit(m.Z)
    xy = p.transform(m.Z)
    d = pd.DataFrame({"PC1": xy[:, 0], "PC2": xy[:, 1], "Klaster": lab.astype(str)})
    fig = px.scatter(
        d, x="PC1", y="PC2", color="Klaster",
        title=f"{algo}, k={seg.K_FINAL} (varians dijelaskan {p.explained_variance_ratio_.sum():.1%})",
    )
    if algo == "K-Means":
        cent_2d = p.transform(m.kmeans.cluster_centers_)
        fig.add_trace(go.Scatter(
            x=cent_2d[:, 0], y=cent_2d[:, 1],
            mode="markers",
            marker=dict(symbol="x", size=14, color="black", line=dict(width=2, color="white")),
            name="Centroids",
        ))
    st.plotly_chart(fig, width="stretch")


def evaluasi():
    st.title("5. Evaluation")
    e = metrics_k3()
    st.caption(f"Perbandingan algoritma pada k = {seg.K_FINAL}")
    st.dataframe(e[["Silhouette", "Davies-Bouldin"]].round(3), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.bar(e.reset_index(), x="Algoritma", y="Silhouette", text_auto=".3f",
                        title="Silhouette (tinggi lebih baik)"), width="stretch")
    b.plotly_chart(px.bar(e.reset_index(), x="Algoritma", y="Davies-Bouldin", text_auto=".3f",
                        title="Davies-Bouldin (rendah lebih baik)"), width="stretch")
    bs, bd = e["Silhouette"].idxmax(), e["Davies-Bouldin"].idxmin()
    st.markdown(f"- Silhouette terbaik: **{bs}** ({e.loc[bs,'Silhouette']:.3f})\n"
                f"- Davies-Bouldin terbaik: **{bd}** ({e.loc[bd,'Davies-Bouldin']:.3f})")
    st.success("Model final: **K-Means (k=3)**. Selisihnya dengan Ward kecil, sedangkan K-Means lebih mudah "
               "ditafsirkan secara bisnis dan bisa memprediksi pelanggan baru lewat centroid.")
    st.markdown('<div class="warn">Silhouette sekitar 0,25 menunjukkan klaster saling tumpang tindih dan batas '
                'antarsegmen tidak tegas. Hal ini wajar pada data perilaku belanja. Segmen sebaiknya dipakai '
                'sebagai panduan, bukan pemisah mutlak.</div>', unsafe_allow_html=True)


def profiling():
    st.title("6. Deployment: Profiling Klaster")
    df, m = get_df().copy(), get_model()
    df["Klaster"] = m.labels
    df["Segmen"] = df["Klaster"].map(m.names)
    cnt = df["Segmen"].value_counts()
    cols_html([card(n, int(c), f"{c/len(df):.0%} pelanggan") for n, c in cnt.items()])

    st.subheader("Rata-rata belanja per segmen (nilai riil)")
    prof = df.groupby("Segmen")[seg.SPEND].mean().round(1)
    st.dataframe(prof, width="stretch")

    st.subheader("Proporsi persentase belanja per segmen (%)")
    pct_df = seg.cluster_share_pct(df, "Segmen").round(2)
    st.dataframe(pct_df, width="stretch")

    scale_mode = st.radio("Skala grafik profil pengeluaran", ["Linear", "Logaritmik (log)"], horizontal=True)
    long = prof.reset_index().melt("Segmen", var_name="Kategori", value_name="Rata-rata belanja")
    fig_bar = px.bar(long, x="Kategori", y="Rata-rata belanja", color="Segmen", barmode="group",
                     log_y=(scale_mode == "Logaritmik (log)"))
    st.plotly_chart(fig_bar, width="stretch")

    z = prof / prof.mean()
    st.plotly_chart(px.imshow(z.round(2), text_auto=True, color_continuous_scale="RdBu_r", aspect="auto",
                            title="Indeks relatif (1 = rata-rata antar segmen)"), width="stretch")

    st.subheader("Hubungan dengan Channel dan Region")
    a, b = st.columns(2)
    ch = pd.crosstab(df["Segmen"], df["Channel"].map(seg.CHANNEL), normalize="index").round(2)
    rg = pd.crosstab(df["Segmen"], df["Region"].map(seg.REGION), normalize="index").round(2)
    a.dataframe(ch, width="stretch")
    b.dataframe(rg, width="stretch")

    st.subheader("Rekomendasi pemasaran")
    for n in cnt.index:
        st.markdown(info(n, seg.RECOMMENDATION[n]), unsafe_allow_html=True)
        st.write("")
    st.download_button("Unduh data berlabel klaster (CSV)", df.to_csv(index=False).encode(),
                     "pelanggan_bersegmen.csv", "text/csv")


def prediksi_satu():
    st.title("7. Prediksi Pelanggan Baru")
    df, m = get_df(), get_model()
    st.caption("Masukkan belanja tahunan pelanggan (semua nilai harus > 0)")
    with st.form("f"):
        vals = {}
        for row in (seg.SPEND[:3], seg.SPEND[3:]):
            for col, name in zip(st.columns(3), row):
                vals[name] = col.number_input(name, min_value=1.0, value=float(df[name].median()), step=100.0)
        go_ = st.form_submit_button("Prediksi segmen", type="primary")
    if go_:
        try:
            res = seg.predict(m, pd.DataFrame([vals])).iloc[0]
        except ValueError as ex:
            st.error(str(ex))
            return
        s = res["Segmen"]
        st.success(f"Pelanggan ini masuk segmen: **{s}**")
        st.markdown(info("Rekomendasi", seg.RECOMMENDATION[s]), unsafe_allow_html=True)
        avg = m.profile.loc[res["Klaster"]]
        comp = pd.DataFrame({
            "Kategori": seg.SPEND * 2,
            "Belanja": list(vals.values()) + list(avg.values),
            "Sumber": ["Pelanggan ini"] * 6 + ["Rata-rata segmen"] * 6,
        })
        st.plotly_chart(px.bar(comp, x="Kategori", y="Belanja", color="Sumber", barmode="group"),
                        width="stretch")
        d = res[[c for c in res.index if c.startswith("Jarak")]].astype(float).round(3)
        st.caption("Jarak ke tiap centroid (data tertransformasi). Makin kecil, makin mirip.")
        st.dataframe(d.to_frame("Jarak"), width="stretch")


def prediksi_massal():
    st.title("8. Prediksi Massal (CSV)")
    m = get_model()
    tpl = get_df()[seg.SPEND].head(5).to_csv(index=False).encode()
    st.download_button("Unduh template CSV", tpl, "template.csv", "text/csv")
    up = st.file_uploader("Unggah CSV dengan kolom: " + ", ".join(seg.SPEND), type="csv")
    if up:
        d = pd.read_csv(up)
        miss = [c for c in seg.SPEND if c not in d.columns]
        if miss:
            st.error(f"Kolom belum ada: {miss}")
            return
        try:
            d_num = d[seg.SPEND].apply(pd.to_numeric, errors="coerce")
            res = seg.predict(m, d_num)
        except ValueError as ex:
            st.error(str(ex))
            return
        st.dataframe(res, width="stretch")
        st.plotly_chart(px.pie(res, names="Segmen", title="Komposisi segmen"), width="stretch")
        st.download_button("Unduh hasil (CSV)", res.to_csv(index=False).encode(), "hasil_segmentasi.csv", "text/csv")


def kesimpulan():
    st.title("Kesimpulan & Saran")
    e, sk = metrics_k3(), skew_df()
    st.subheader("Temuan")
    st.markdown(
        f"1. Data bersih (tanpa missing value dan duplikat) tetapi sangat menceng; rata-rata |skewness| turun dari "
        f"{sk['Data asli'].abs().mean():.2f} menjadi {sk['Box-Cox'].abs().mean():.3f} setelah Box-Cox.\n"
        f"2. Pada k=3, K-Means unggul di Silhouette ({e.loc['K-Means','Silhouette']:.3f}) dan Ward unggul di "
        f"Davies-Bouldin ({e.loc['Hierarchical (Ward)','Davies-Bouldin']:.3f}).\n"
        "3. K-Means dipilih karena keseimbangan performa dan kemudahan interpretasi bisnis.\n"
        "4. Terbentuk tiga segmen: Ritel Grocery & Kebersihan, Horeca Fresh & Frozen Besar, dan Horeca Volume Kecil.")
    st.subheader("Keterbatasan")
    st.markdown("- Silhouette sekitar 0,25 berarti pemisahan klaster lemah dan banyak tumpang tindih.\n"
                "- Tidak ada label kebenaran, sehingga evaluasi hanya internal.\n"
                "- Box-Cox hanya bisa dipakai pada nilai belanja > 0.\n"
                "- Data hanya 440 pelanggan dari satu distributor.")
    st.subheader("Saran")
    st.markdown("- Uji DBSCAN atau pengurangan dimensi sebelum clustering.\n"
                "- Tambah fitur seperti frekuensi pembelian dan margin.\n"
                "- Validasi segmen bersama tim pemasaran lewat uji kampanye.")
    st.subheader("REST API inferensi")
    st.code("uvicorn api:app --reload\n\n"
            "curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \\\n"
            "  -d '{\"Fresh\":12000,\"Milk\":9000,\"Grocery\":12000,\"Frozen\":1500,"
            "\"Detergents_Paper\":5000,\"Delicassen\":1500}'", language="bash")