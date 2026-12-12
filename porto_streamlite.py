import streamlit as st
import numpy as np
import pandas as pd

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Dashboard Solusi SPL - Distribusi Pipa Kilang",
    page_icon="🛢️",
    layout="wide"
)

st.title("🛢️ Dashboard Simulasi Distribusi Debit Pipa Kilang (Solusi SPL)")
st.caption("Perhitungan Otomatis Rank, RREF, Solusi Umum, Simulasi Katup Bebas t ∈ [10, 60] L/detik, dan Verifikasi Galat Ax − b")

# ==========================================
# FUNGSI PERHITUNGAN ALJABAR MATRIKS (NUMPY)
# ==========================================
def hitung_rref(matriks, tol=1e-9):
    """Menghitung Bentuk Eselon Baris Tereduksi (RREF) dan indeks kolom pivot menggunakan eliminasi Gauss-Jordan."""
    M = matriks.astype(float).copy()
    jumlah_baris, jumlah_kolom = M.shape
    kolom_pivot = []
    r = 0

    for c in range(jumlah_kolom):
        if r >= jumlah_baris:
            break
        # Pivoting parsial untuk kestabilan numerik
        baris_pivot = r + int(np.argmax(np.abs(M[r:, c])))
        if abs(M[baris_pivot, c]) <= tol:
            M[r:, c] = 0.0
            continue

        # Tukar baris dan normalisasi baris pivot
        M[[r, baris_pivot]] = M[[baris_pivot, r]]
        M[r] = M[r] / M[r, c]

        # Eliminasi elemen di atas dan di bawah pivot
        for i in range(jumlah_baris):
            if i != r and abs(M[i, c]) > tol:
                M[i] = M[i] - M[i, c] * M[r]

        kolom_pivot.append(c)
        r += 1

    M[np.abs(M) <= tol] = 0.0
    return M, kolom_pivot


def format_angka(val):
    """Merapikan tampilan angka bilangan bulat vs desimal."""
    if abs(val - round(val)) < 1e-7:
        return f"{int(round(val))}"
    return f"{val:.2f}"


# ==========================================
# INISIALISASI DATA STUDI KASUS DEFAULT
# ==========================================
if "reset_counter" not in st.session_state:
    st.session_state.reset_counter = 0

default_A = np.array([
    [1.0,  0.0, -1.0, 1.0],
    [1.0,  1.0,  0.0, 0.0],
    [0.0,  1.0,  1.0, 0.0],
    [0.0,  0.0,  0.0, 1.0]
])
default_b = np.array([40.0, 50.0, 60.0, 50.0])

nama_simpul = ["Simpul A", "Simpul B", "Simpul C", "Simpul D"]
nama_pipa = ["x1 (A→B)", "x2 (C→B)", "x3 (C→A)", "x4 (A→D)"]

# ==========================================
# BAGIAN 1: INPUT MATRIKS A & VEKTOR b
# ==========================================
st.subheader("1. Input Matriks Topologi Pipa (A) dan Vektor Debit Eksternal (b)")

col_reset, _ = st.columns([1, 4])
if col_reset.button("🔄 Reset ke Data Studi Kasus Default"):
    st.session_state.reset_counter += 1
    st.rerun()

col_in_A, col_in_b = st.columns([2.2, 1])

with col_in_A:
    st.markdown("**Matriks Topologi Pipa $A$ ($4 \\times 4$)** *(ubah nilai sel jika ingin menguji skenario jaringan baru)*")
    df_A_init = pd.DataFrame(default_A, index=nama_simpul, columns=nama_pipa)
    edited_df_A = st.data_editor(
        df_A_init,
        key=f"editor_A_{st.session_state.reset_counter}",
        use_container_width=True
    )

with col_in_b:
    st.markdown("**Vektor Debit Eksternal $\\mathbf{b}$ ($4 \\times 1$)** *(L/detik)*")
    df_b_init = pd.DataFrame({"Debit b (L/dtk)": default_b}, index=nama_simpul)
    edited_df_b = st.data_editor(
        df_b_init,
        key=f"editor_b_{st.session_state.reset_counter}",
        use_container_width=True
    )

A = np.nan_to_num(edited_df_A.to_numpy(dtype=float), nan=0.0)
b = np.nan_to_num(edited_df_b["Debit b (L/dtk)"].to_numpy(dtype=float), nan=0.0)
Ab = np.column_stack((A, b))
n_vars = A.shape[1]

# ==========================================
# BAGIAN 2: PERHITUNGAN OTOMATIS RANK, RREF & SOLUSI UMUM
# ==========================================
st.markdown("---")
st.subheader("2. Perhitungan Otomatis Rank, Bentuk Eselon Baris Tereduksi (RREF), dan Solusi Umum")

rref_A, pivot_A = hitung_rref(A)
rref_Ab, pivot_Ab = hitung_rref(Ab)

rank_A = len(pivot_A)
rank_Ab = len(pivot_Ab)
nullity_A = n_vars - rank_A

# Cek konsistensi SPL
konsisten = (rank_A == rank_Ab)

m1, m2, m3, m4 = st.columns(4)
m1.metric("rank(A)", f"{rank_A}")
m2.metric("rank([A | b])", f"{rank_Ab}")
m3.metric("Variabel Bebas (Nullity)", f"{nullity_A if konsisten else '-'}")
m4.metric(
    "Status Sistem (SPL)",
    "KONSISTEN" if konsisten else "TIDAK KONSISTEN",
    delta="Banyak Solusi" if (konsisten and nullity_A > 0) else ("Solusi Tunggal" if konsisten else "Tidak Ada Solusi"),
    delta_color="normal" if konsisten else "inverse"
)

col_rref, col_sol = st.columns([1.15, 1])

with col_rref:
    st.markdown("**Bentuk Eselon Baris Tereduksi — $\\text{RREF}([A \\mid \\mathbf{b}])$**")
    df_rref_Ab = pd.DataFrame(
        rref_Ab,
        index=[f"Baris {i+1}" for i in range(A.shape[0])],
        columns=nama_pipa + ["b (RREF)"]
    )
    st.dataframe(df_rref_Ab.style.format("{:.2f}"), use_container_width=True)

with col_sol:
    st.markdown("**Solusi Umum Sistem Persamaan Linier**")
    if not konsisten:
        st.error(
            "❌ **Sistem Tidak Konsisten (`rank(A) < rank([A | b])`)**: "
            "Terdapat ketimpangan total suplai masuk dan keluar pada jaringan sehingga tidak ada kombinasi debit yang memenuhi sistem."
        )
    else:
        kolom_bebas = [j for j in range(n_vars) if j not in pivot_A]

        # Konstruksi solusi khusus x_p (dengan semua variabel bebas = 0)
        x_p = np.zeros(n_vars)
        for idx_baris, col_p in enumerate(pivot_A):
            x_p[col_p] = rref_Ab[idx_baris, -1]

        # Konstruksi vektor basis ruang null untuk setiap variabel bebas
        basis_null = []
        for col_f in kolom_bebas:
            v = np.zeros(n_vars)
            v[col_f] = 1.0
            for idx_baris, col_p in enumerate(pivot_A):
                v[col_p] = -rref_Ab[idx_baris, col_f]
            basis_null.append(v)

        # Susun ekspresi LaTeX solusi umum
        xp_str = r" \\ ".join([format_angka(val) for val in x_p])
        latex_solusi = rf"\mathbf{{x}} = \begin{{bmatrix}} {xp_str} \end{{bmatrix}}"

        if len(basis_null) == 1:
            vh_str = r" \\ ".join([format_angka(val) for val in basis_null[0]])
            latex_solusi += rf" + t \begin{{bmatrix}} {vh_str} \end{{bmatrix}}, \quad t \in \mathbb{{R}}"
        else:
            for idx_v, v_vec in enumerate(basis_null):
                vh_str = r" \\ ".join([format_angka(val) for val in v_vec])
                latex_solusi += rf" + t_{{{idx_v+1}}} \begin{{bmatrix}} {vh_str} \end{{bmatrix}}"

        st.latex(latex_solusi)

        if len(basis_null) > 0:
            st.info(
                f"Variabel bebas berada pada kolom ke-{[c+1 for c in kolom_bebas]} "
                f"({', '.join([nama_pipa[c] for c in kolom_bebas])}). "
                "Gunakan penggeser (slider) katup di bawah untuk menyimulasikan distribusi debit secara real-time."
            )

# ==========================================
# BAGIAN 3: SIMULASI KATUP t[10, 60], GRAFIK BATANG & VERIFIKASI GALAT
# ==========================================
if konsisten:
    st.markdown("---")
    st.subheader("3. Simulasi Katup Pengatur Variabel Bebas t ∈ [10, 60] L/detik & Verifikasi Galat")

    x_aktual = x_p.copy()

    if len(basis_null) == 0:
        st.info("Sistem memiliki solusi tunggal (0 variabel bebas), sehingga debit pipa bernilai tetap.")
    elif len(basis_null) == 1:
        t_val = st.slider(
            "🎛️ Katup Pengatur Variabel Bebas t [10, 60] (liter/detik)",
            min_value=10.0,
            max_value=60.0,
            value=35.0,
            step=0.5,
            help="Geser katup untuk mengatur laju aliran sirkulasi internal t pada rentang operasional fisik layak 10 hingga 60 liter/detik."
        )
        x_aktual = x_p + t_val * basis_null[0]
    else:
        cols_slider = st.columns(len(basis_null))
        for idx_v, v_vec in enumerate(basis_null):
            with cols_slider[idx_v]:
                t_i = st.slider(
                    f"🎛️ Katup Variabel Bebas t{idx_v+1} [10, 60] (L/detik)",
                    min_value=10.0,
                    max_value=60.0,
                    value=35.0,
                    step=0.5,
                    key=f"slider_t_{idx_v}"
                )
                x_aktual = x_aktual + t_i * v_vec

    # Tampilkan Debit Tiap Ruas Pipa Secara Real-Time
    layak_fisik = np.all(x_aktual >= -1e-9)
    if layak_fisik:
        st.success("✅ **Status Operasional Layak Fisik:** Seluruh ruas pipa memiliki debit non-negatif ($x_i \\ge 0$).")
    else:
        st.warning("⚠️ **Peringatan Fisik:** Terdapat ruas pipa dengan debit negatif ($x_i < 0$, aliran berbalik arah dari topologi).")

    cols_pipa = st.columns(n_vars)
    for i in range(n_vars):
        cols_pipa[i].metric(
            label=f"Ruas Pipa {nama_pipa[i]}",
            value=f"{x_aktual[i]:.2f} L/dtk",
            delta="Layak (≥ 0)" if x_aktual[i] >= -1e-9 else "Negatif (< 0)",
            delta_color="normal" if x_aktual[i] >= -1e-9 else "inverse"
        )

    # Grafik Batang & Verifikasi Galat Ax - b
    col_chart, col_err = st.columns([1.2, 1])

    with col_chart:
        st.markdown("**Grafik Batang Distribusi Aliran Tiap Ruas Pipa (L/detik)**")
        df_chart = pd.DataFrame({
            "Ruas Pipa": nama_pipa,
            "Debit Aliran (L/detik)": x_aktual
        }).set_index("Ruas Pipa")
        st.bar_chart(df_chart, height=320)

    with col_err:
        st.markdown("**Verifikasi Galat Kesetimbangan ($A\\mathbf{x} - \\mathbf{b}$)**")
        Ax_hitung = A @ x_aktual
        vektor_galat = Ax_hitung - b
        norma_galat = float(np.linalg.norm(vektor_galat))

        df_verifikasi = pd.DataFrame({
            "Simpul": nama_simpul,
            "Hasil Ax": np.round(Ax_hitung, 6),
            "Target b": np.round(b, 6),
            "Galat (Ax - b)": np.round(vektor_galat, 10)
        })
        st.dataframe(df_verifikasi, hide_index=True, use_container_width=True)

        st.metric(
            label="Norma Galat Total ‖Ax − b‖₂",
            value=f"{norma_galat:.2e} L/dtk",
            delta="Akurat (Galat ≈ 0)" if norma_galat < 1e-7 else "Terdeteksi Penyimpangan"
        )