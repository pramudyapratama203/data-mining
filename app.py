from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder


st.set_page_config(
    page_title="Final Project Data Mining - Market Basket Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.0rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .sub-title {
            font-size: 1.0rem;
            color: #6b7280;
            margin-bottom: 1.25rem;
        }
        .metric-card {
            background-color: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.18);
            border-radius: 10px;
            padding: 1rem 1.1rem;
        }
        div[data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.06);
            border: 1px solid rgba(128, 128, 128, 0.16);
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


APP_DIR = Path(__file__).resolve().parent
DEFAULT_TX_PATHS = [
    APP_DIR / "data" / "Anonymous Transactional Dataset" / "Transactions.csv",
    APP_DIR / "Transactions.csv",
]
DEFAULT_PR_PATHS = [
    APP_DIR / "data" / "Anonymous Transactional Dataset" / "Products.csv",
    APP_DIR / "Products.csv",
]


def build_product_key(name: str, variant: str) -> str:
    clean_name = str(name).strip()
    clean_var = str(variant).strip()
    if clean_var in ("", "-", "nan", "None"):
        return clean_name
    return f"{clean_name} ({clean_var})"


def find_default_file(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.exists():
            return path
    return None


@st.cache_data(show_spinner=False)
def load_raw_data(
    tx_bytes: bytes | None = None,
    pr_bytes: bytes | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    if tx_bytes is not None and pr_bytes is not None:
        tx = pd.read_csv(io.BytesIO(tx_bytes))
        pr = pd.read_csv(io.BytesIO(pr_bytes))
        return tx, pr, "Uploaded Files"

    tx_path = find_default_file(DEFAULT_TX_PATHS)
    pr_path = find_default_file(DEFAULT_PR_PATHS)
    if tx_path is not None and pr_path is not None:
        tx = pd.read_csv(tx_path)
        pr = pd.read_csv(pr_path)
        return tx, pr, str(tx_path.parent)

    raise FileNotFoundError(
        "File Transactions.csv dan Products.csv tidak ditemukan. "
        "Silakan unggah dataset melalui sidebar."
    )


def load_from_zip(zip_bytes: bytes) -> Tuple[bytes, bytes]:
    tx_data = None
    pr_data = None
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            lower = name.lower()
            if lower.endswith("transactions.csv"):
                tx_data = zf.read(name)
            elif lower.endswith("products.csv"):
                pr_data = zf.read(name)
    if tx_data is None or pr_data is None:
        raise ValueError("ZIP harus berisi file Transactions.csv dan Products.csv.")
    return tx_data, pr_data


@st.cache_data(show_spinner=False)
def prepare_data(tx_raw: pd.DataFrame, pr_raw: pd.DataFrame) -> dict:
    tx = tx_raw.copy()
    pr = pr_raw.copy()

    for col in ["ProductName", "Variant", "Category", "Description"]:
        if col in pr.columns:
            pr[col] = pr[col].astype(str).str.strip()
    pr["Price"] = pd.to_numeric(pr["Price"], errors="coerce")
    pr["ProductKey"] = [
        build_product_key(n, v) for n, v in zip(pr["ProductName"], pr["Variant"])
    ]
    pr["ProductKeyDisplay"] = pr["ProductKey"].str.replace(
        "Ice Houesblend", "Ice Houseblend", regex=False
    )

    typo_rows = pr[pr["Variant"].str.contains("Houesblend", case=False, na=False)]

    for col in ["Outlet", "ReceiptNumber", "Items", "PaymentMethod"]:
        if col in tx.columns:
            tx[col] = tx[col].astype(str).str.strip()

    tx["Date"] = pd.to_datetime(tx["Date"], errors="coerce")
    tx["NetSales"] = pd.to_numeric(tx["NetSales"], errors="coerce")
    tx["Tax"] = pd.to_numeric(tx["Tax"], errors="coerce")
    tx["TotalAmount"] = pd.to_numeric(tx["TotalAmount"], errors="coerce")
    tx["TotalItem"] = pd.to_numeric(tx["TotalItem"], errors="coerce")
    tx["UseLoyaltyCard"] = pd.to_numeric(tx["UseLoyaltyCard"], errors="coerce").astype("Int64")

    time_parsed = pd.to_datetime(tx["Time"], format="%H:%M:%S", errors="coerce")
    tx["Hour"] = time_parsed.dt.hour
    tx["YearMonth"] = tx["Date"].dt.to_period("M").astype(str)
    tx["MonthName"] = tx["Date"].dt.strftime("%Y-%m")
    tx["DayOfWeek"] = tx["Date"].dt.dayofweek
    day_map = {
        0: "Senin",
        1: "Selasa",
        2: "Rabu",
        3: "Kamis",
        4: "Jumat",
        5: "Sabtu",
        6: "Minggu",
    }
    tx["DayName"] = tx["DayOfWeek"].map(day_map)
    tx["IsWeekend"] = tx["DayOfWeek"].isin([5, 6])

    def map_timeslot(h: float) -> str:
        if pd.isna(h):
            return "Unknown"
        h = int(h)
        if 7 <= h <= 10:
            return "Pagi (07-10)"
        if 11 <= h <= 14:
            return "Siang (11-14)"
        if 15 <= h <= 17:
            return "Sore (15-17)"
        return "Malam (18-22)"

    tx["TimeSlot"] = tx["Hour"].map(map_timeslot)

    tx["ItemList"] = tx["Items"].apply(
        lambda s: [x.strip() for x in str(s).split(",") if x.strip()]
    )
    tx["ParsedItemCount"] = tx["ItemList"].apply(len)

    key_to_cat = dict(zip(pr["ProductKey"], pr["Category"]))
    key_to_display = dict(zip(pr["ProductKey"], pr["ProductKeyDisplay"]))
    key_to_price = dict(zip(pr["ProductKey"], pr["Price"]))

    tx["ItemDisplayList"] = tx["ItemList"].apply(
        lambda lst: [key_to_display.get(x, x) for x in lst]
    )
    tx["CategoryList"] = tx["ItemList"].apply(
        lambda lst: [key_to_cat.get(x, "Unknown") for x in lst]
    )
    tx["CategoryUniqueList"] = tx["CategoryList"].apply(lambda lst: sorted(set(lst)))

    tx["IsLoyaltyFree"] = (tx["TotalAmount"] == 0) & (tx["UseLoyaltyCard"] == 1)

    exploded = tx[
        [
            "ReceiptNumber",
            "Outlet",
            "Date",
            "YearMonth",
            "Hour",
            "TimeSlot",
            "DayName",
            "PaymentMethod",
            "UseLoyaltyCard",
            "IsLoyaltyFree",
            "TotalItem",
            "ItemList",
        ]
    ].explode("ItemList")
    exploded = exploded.rename(columns={"ItemList": "ProductKey"})
    exploded["ProductDisplay"] = exploded["ProductKey"].map(key_to_display).fillna(
        exploded["ProductKey"]
    )
    exploded["Category"] = exploded["ProductKey"].map(key_to_cat).fillna("Unknown")
    exploded["UnitPrice"] = exploded["ProductKey"].map(key_to_price).fillna(0.0)

    tx_unique_items = set(exploded["ProductKey"].dropna().unique())
    pr_unique_items = set(pr["ProductKey"].dropna().unique())
    unmapped_tx = sorted(tx_unique_items - pr_unique_items)
    unused_products = sorted(pr_unique_items - tx_unique_items)

    return {
        "tx": tx,
        "pr": pr,
        "exploded": exploded,
        "typo_count": len(typo_rows),
        "unmapped_tx": unmapped_tx,
        "unused_products": unused_products,
        "tx_unique_items": len(tx_unique_items),
        "pr_unique_items": len(pr_unique_items),
    }


@st.cache_data(show_spinner=False)
def run_association_mining(
    baskets: list[list[str]],
    algorithm: str,
    min_support: float,
    min_confidence: float,
    min_lift: float,
    max_len: int | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    if not baskets:
        return pd.DataFrame(), pd.DataFrame(), 0.0

    te = TransactionEncoder()
    te_ary = te.fit(baskets).transform(baskets)
    basket_df = pd.DataFrame(te_ary, columns=te.columns_)

    start = time.perf_counter()
    if algorithm == "Apriori":
        freq = apriori(
            basket_df,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len,
        )
    else:
        freq = fpgrowth(
            basket_df,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len,
        )
    elapsed = time.perf_counter() - start

    if freq.empty:
        return freq, pd.DataFrame(), elapsed

    freq = freq.copy()
    freq["itemset_len"] = freq["itemsets"].apply(len)

    if (freq["itemset_len"] >= 2).sum() == 0:
        return freq, pd.DataFrame(), elapsed

    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    if rules.empty:
        return freq, rules, elapsed

    rules = rules[rules["lift"] >= min_lift].copy()
    if rules.empty:
        return freq, rules, elapsed

    rules["antecedents_str"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    rules["consequents_str"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
    rules["rule_label"] = rules["antecedents_str"] + "  →  " + rules["consequents_str"]
    rules = rules.sort_values(by=["lift", "confidence", "support"], ascending=False).reset_index(
        drop=True
    )
    return freq, rules, elapsed


def build_network_figure(rules_df: pd.DataFrame, max_rules: int = 20) -> go.Figure:
    top = rules_df.head(max_rules).copy()
    nodes = sorted(set(top["antecedents_str"]).union(set(top["consequents_str"])))
    n = len(nodes)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {node: (float(np.cos(a)), float(np.sin(a))) for node, a in zip(nodes, angles)}

    fig = go.Figure()

    lift_min = top["lift"].min()
    lift_max = top["lift"].max()
    for _, row in top.iterrows():
        x0, y0 = pos[row["antecedents_str"]]
        x1, y1 = pos[row["consequents_str"]]
        norm = 0.5 if lift_max == lift_min else (row["lift"] - lift_min) / (lift_max - lift_min)
        width = 1.2 + norm * 4.5
        opacity = 0.35 + norm * 0.55

        fig.add_trace(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(width=width, color=f"rgba(37, 99, 235, {opacity:.2f})"),
                hoverinfo="text",
                text=(
                    f"{row['rule_label']}<br>"
                    f"Support: {row['support']:.4f}<br>"
                    f"Confidence: {row['confidence']:.3f}<br>"
                    f"Lift: {row['lift']:.3f}"
                ),
                showlegend=False,
            )
        )

    deg = {node: 0 for node in nodes}
    for _, row in top.iterrows():
        deg[row["antecedents_str"]] += 1
        deg[row["consequents_str"]] += 1

    fig.add_trace(
        go.Scatter(
            x=[pos[k][0] for k in nodes],
            y=[pos[k][1] for k in nodes],
            mode="markers+text",
            text=nodes,
            textposition="top center",
            hovertext=[f"{k} (terlibat di {deg[k]} rules)" for k in nodes],
            hoverinfo="text",
            marker=dict(
                size=[18 + deg[k] * 4 for k in nodes],
                color=[deg[k] for k in nodes],
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Jumlah<br>Koneksi"),
                line=dict(width=1.5, color="white"),
            ),
            showlegend=False,
        )
    )

    fig.update_layout(
        title=f"Graf Jaringan Asosiasi (Top {len(top)} Rules berdasarkan Lift)",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.45, 1.45]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.35, 1.35]),
        height=520,
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig


def format_idr(value: float) -> str:
    return f"Rp {value:,.0f}".replace(",", ".")


with st.sidebar:
    with st.expander("Upload Dataset", expanded=True):
        st.caption(
            "Silakan upload file ZIP dataset atau upload kedua file CSV di bawah ini."
        )
        uploaded_zip = st.file_uploader("Upload ZIP dataset", type=["zip"])
        uploaded_tx = st.file_uploader("Atau upload Transactions.csv", type=["csv"])
        uploaded_pr = st.file_uploader("Dan upload Products.csv", type=["csv"])

try:
    if uploaded_zip is not None:
        tx_b, pr_b = load_from_zip(uploaded_zip.getvalue())
        tx_raw, pr_raw, source_label = load_raw_data(tx_b, pr_b)
    elif uploaded_tx is not None and uploaded_pr is not None:
        tx_raw, pr_raw, source_label = load_raw_data(
            uploaded_tx.getvalue(), uploaded_pr.getvalue()
        )
    else:
        st.markdown(
            '<div class="main-title">Analisis Pola Pembelian Coffee Shop dengan Association Rules</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="sub-title">'
            'Dibuat oleh Kelompok 7:<br>'
            'Devano Agastya H (24082010133) | '
            'Farel Fazriel Marbella (24082010159) | '
            'Putu Pramudya Pratama (24082010113) | '
            'Dwiki Aulia Rahman (24082010153)'
            '</div>',
            unsafe_allow_html=True,
        )
        st.info(
            "Dataset belum diupload. Silakan upload file **ZIP dataset** atau kedua file "
            "**Transactions.csv** dan **Products.csv** di panel kiri. "
            "Setelah diupload, semua hasil analisis dan grafik akan muncul otomatis."
        )
        st.stop()
except Exception as exc:
    st.error(f"Gagal memuat dataset: {exc}")
    st.stop()

prep = prepare_data(tx_raw, pr_raw)
tx_all: pd.DataFrame = prep["tx"]
pr_all: pd.DataFrame = prep["pr"]
exp_all: pd.DataFrame = prep["exploded"]

with st.sidebar:
    st.success(f"Data aktif: **{len(tx_all):,}** transaksi | **{len(pr_all)}** produk")
    st.divider()
    st.markdown("### Filter Global")

    outlets_available = sorted(tx_all["Outlet"].dropna().unique().tolist())
    selected_outlets = st.multiselect(
        "Outlet",
        options=outlets_available,
        default=outlets_available,
    )

    min_date = tx_all["Date"].min().date()
    max_date = tx_all["Date"].max().date()
    date_range = st.date_input(
        "Rentang Tanggal",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    exclude_loyalty_free = st.checkbox(
        "Kecualikan transaksi Loyalty Gratis (TotalAmount = 0)",
        value=False,
        help="Berguna untuk menganalisis pendapatan aktual dari transaksi berbayar.",
    )


if not selected_outlets:
    st.warning("Pilih minimal satu outlet pada sidebar.")
    st.stop()

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_date, end_date = pd.to_datetime(min_date), pd.to_datetime(max_date)

mask = (
    tx_all["Outlet"].isin(selected_outlets)
    & (tx_all["Date"] >= start_date)
    & (tx_all["Date"] <= end_date)
)
if exclude_loyalty_free:
    mask = mask & (~tx_all["IsLoyaltyFree"])

tx_f = tx_all[mask].copy()
exp_f = exp_all[exp_all["ReceiptNumber"].isin(tx_f["ReceiptNumber"])].copy()

if tx_f.empty:
    st.warning("Tidak ada transaksi pada filter yang dipilih.")
    st.stop()


st.markdown(
    '<div class="main-title">Analisis Pola Pembelian Coffee Shop dengan Association Rules</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">'
    f'Periode {start_date.strftime("%d %b %Y")} s.d. {end_date.strftime("%d %b %Y")}<br>'
    'Dibuat oleh Kelompok 7: '
    'Devano Agastya H (24082010133) | '
    'Farel Fazriel Marbella (24082010159) | '
    'Putu Pramudya Pratama (24082010113) | '
    'Dwiki Aulia Rahman (24082010153)'
    '</div>',
    unsafe_allow_html=True,
)

tabs = st.tabs(
    [
        "1. Ringkasan dan Masalah",
        "2. Cek Data dan Grafik",
        "3. Persiapan Data",
        "4. Analisis Pola Belanja",
        "5. Uji dan Evaluasi",
        "6. Pembahasan dan Kesimpulan",
    ]
)


with tabs[0]:
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Transaksi", f"{len(tx_f):,}")
    col2.metric("Total Pendapatan", format_idr(tx_f["TotalAmount"].sum()))
    col3.metric("Rata-rata / Struk", format_idr(tx_f["TotalAmount"].mean()))
    col4.metric(
        "Transaksi Multi-Item",
        f"{(tx_f['ParsedItemCount'] >= 2).sum():,}",
        f"{(tx_f['ParsedItemCount'] >= 2).mean() * 100:.1f}%",
    )
    col5.metric(
        "Transaksi Loyalty Gratis",
        f"{tx_f['IsLoyaltyFree'].sum():,}",
        f"{tx_f['IsLoyaltyFree'].mean() * 100:.1f}%",
    )

    st.divider()
    c_left, c_right = st.columns([1.2, 1])

    with c_left:
        st.subheader("Latar Belakang dan Rumusan Masalah")
        st.markdown(
            """
            Kedai kopi dengan beberapa cabang mencatat banyak transaksi setiap hari.
            Dengan melihat **pola belanja pelanggan**, kita bisa tahu produk atau kategori apa
            yang sering dibeli bersamaan dalam satu struk. Informasi ini berguna untuk membuat
            **paket promo**, **saran menu di kasir**, dan memantau penjualan tiap cabang.

            **Rumusan Masalah:**
            1. Bagaimana kondisi penjualan berdasarkan cabang, jam, metode bayar, dan kategori menu?
            2. Produk atau kategori apa yang sering dibeli bersamaan?
            3. Apakah pola belanja yang ditemukan tetap sama di waktu yang berbeda?
            4. Saran bisnis apa yang bisa diterapkan dari hasil analisis ini?
            """
        )

    with c_right:
        st.subheader("Tujuan dan Metode Analisis")
        st.markdown(
            """
            - **Metode Utama**: **Association Rules** (mencari produk yang sering dibeli bareng)
            - **Alasan Dipilih**: Data berisi nomor struk (`ReceiptNumber`) dan daftar barang (`Items`)
              tanpa label khusus, jadi metode ini paling cocok dibanding Klasifikasi.
            - **Algoritma**: Membandingkan **Apriori** dan **FP-Growth**.
            - **Ukuran Hasil**: `Support` (seberapa sering muncul), `Confidence` (seberapa yakin pasangan dibeli),
              dan `Lift` (seberapa kuat hubungannya).
            - **Pengujian**: Memisahkan data lama dan data baru agar hasil tidak menipu.
            """
        )


with tabs[1]:
    st.subheader("Ringkasan dan Kualitas Data Mentah")

    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Jumlah Transaksi Mentah", f"{len(tx_raw):,}")
    q2.metric("Data Kosong (Missing)", int(tx_raw.isna().sum().sum()))
    q3.metric("Data Ganda (Duplikat)", int(tx_raw.duplicated().sum()))
    q4.metric("Total Daftar Produk", f"{len(pr_raw):,}")

    with st.expander("Lihat Contoh Data Mentah", expanded=False):
        t_left, t_right = st.columns(2)
        with t_left:
            st.markdown("**Transactions.csv (10 baris pertama)**")
            st.dataframe(tx_raw.head(10), use_container_width=True)
        with t_right:
            st.markdown("**Products.csv (10 baris pertama)**")
            st.dataframe(pr_raw.head(10), use_container_width=True)

    st.markdown("**Hal Penting yang Ditemukan di Data:**")
    st.markdown(
        f"""
        - Setiap struk hanya berisi **1** atau **2** item (tidak ada transaksi lebih dari 2 item).
        - Ada **{int((tx_all['TotalAmount'] == 0).sum()):,}** transaksi dengan total bayar **Rp 0**, dan semuanya
          memakai kartu loyalty (`UseLoyaltyCard = 1`) alias penukaran poin gratis.
        - Semua **{prep['tx_unique_items']}** nama produk di transaksi cocok **100%** dengan daftar di `Products.csv`
          (`{len(prep['unmapped_tx'])}` tidak cocok).
        - Ada **{len(prep['unused_products'])}** produk di `Products.csv` yang belum pernah muncul di transaksi
          (`{', '.join(prep['unused_products']) if prep['unused_products'] else '-'}`, keduanya gratis/Rp 0).
        - Ada **{prep['typo_count']}** salah ketik pada nama varian (`Ice Houesblend` dirapikan tampilannya menjadi `Ice Houseblend`).
        """
    )

    st.divider()
    st.subheader("Grafik Eksplorasi Data (EDA)")

    e1, e2 = st.columns(2)
    with e1:
        outlet_stats = (
            tx_f.groupby("Outlet", as_index=False)
            .agg(
                Transaksi=("ReceiptNumber", "count"),
                Pendapatan=("TotalAmount", "sum"),
                RataStruk=("TotalAmount", "mean"),
                MultiItemPct=("ParsedItemCount", lambda s: (s >= 2).mean() * 100),
            )
            .sort_values("Transaksi", ascending=False)
        )
        fig_outlet = px.bar(
            outlet_stats,
            x="Outlet",
            y="Transaksi",
            color="Outlet",
            text_auto=",",
            title="Distribusi Jumlah Transaksi per Outlet",
        )
        fig_outlet.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig_outlet, use_container_width=True)

    with e2:
        pay_stats = (
            tx_f.groupby("PaymentMethod", as_index=False)
            .agg(Transaksi=("ReceiptNumber", "count"))
            .sort_values("Transaksi", ascending=False)
        )
        fig_pay = px.pie(
            pay_stats,
            names="PaymentMethod",
            values="Transaksi",
            hole=0.45,
            title="Proporsi Metode Pembayaran",
        )
        fig_pay.update_layout(height=360)
        st.plotly_chart(fig_pay, use_container_width=True)

    e3, e4 = st.columns(2)
    with e3:
        monthly = (
            tx_f.groupby(["YearMonth", "Outlet"], as_index=False)
            .agg(Transaksi=("ReceiptNumber", "count"), Pendapatan=("TotalAmount", "sum"))
            .sort_values("YearMonth")
        )
        fig_month = px.line(
            monthly,
            x="YearMonth",
            y="Transaksi",
            color="Outlet",
            markers=True,
            title="Tren Transaksi Bulanan per Outlet",
        )
        fig_month.update_layout(xaxis_title="Bulan", height=360)
        st.plotly_chart(fig_month, use_container_width=True)

    with e4:
        hourly = (
            tx_f.groupby("Hour", as_index=False)
            .agg(Transaksi=("ReceiptNumber", "count"))
            .sort_values("Hour")
        )
        fig_hour = px.bar(
            hourly,
            x="Hour",
            y="Transaksi",
            title="Distribusi Transaksi Berdasarkan Jam Operasional",
            text_auto=True,
        )
        fig_hour.update_layout(xaxis=dict(dtick=1), height=360)
        st.plotly_chart(fig_hour, use_container_width=True)

    day_order = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
    heat_df = (
        tx_f.pivot_table(
            index="DayName",
            columns="Hour",
            values="ReceiptNumber",
            aggfunc="count",
            fill_value=0,
        )
        .reindex([d for d in day_order if d in tx_f["DayName"].unique()])
    )
    fig_heat = px.imshow(
        heat_df,
        labels=dict(x="Jam", y="Hari", color="Transaksi"),
        title="Heatmap Kepadatan Transaksi (Hari × Jam)",
        aspect="auto",
        color_continuous_scale="YlOrRd",
    )
    fig_heat.update_layout(height=360)
    st.plotly_chart(fig_heat, use_container_width=True)

    e5, e6 = st.columns(2)
    with e5:
        cat_stats = (
            exp_f.groupby("Category", as_index=False)
            .agg(JumlahTerjual=("ReceiptNumber", "count"))
            .sort_values("JumlahTerjual", ascending=True)
        )
        fig_cat = px.bar(
            cat_stats,
            x="JumlahTerjual",
            y="Category",
            orientation="h",
            text_auto=",",
            color="JumlahTerjual",
            color_continuous_scale="Teal",
            title="Total Unit Terjual per Kategori Produk",
        )
        fig_cat.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig_cat, use_container_width=True)

    with e6:
        top_n = st.slider("Jumlah Top Produk", min_value=10, max_value=25, value=15, key="eda_topn")
        prod_stats = (
            exp_f.groupby(["ProductDisplay", "Category"], as_index=False)
            .agg(JumlahTerjual=("ReceiptNumber", "count"))
            .sort_values("JumlahTerjual", ascending=False)
            .head(top_n)
            .sort_values("JumlahTerjual", ascending=True)
        )
        fig_prod = px.bar(
            prod_stats,
            x="JumlahTerjual",
            y="ProductDisplay",
            color="Category",
            orientation="h",
            text_auto=True,
            title=f"Top {top_n} Produk Paling Sering Dibeli",
        )
        fig_prod.update_layout(height=400, yaxis_title="")
        st.plotly_chart(fig_prod, use_container_width=True)


with tabs[2]:
    st.subheader("Langkah Persiapan Data")
    st.markdown(
        """
        Berikut langkah merapikan data sebelum dianalisis beserta alasannya:
        """
    )

    prep_steps = pd.DataFrame(
        [
            {
                "Tahap": "1. Rapikan Tipe Data",
                "Operasi": "Ubah format tanggal, jam, harga, pajak, total bayar, jumlah item, dan loyalty card",
                "Alasan": "Supaya perhitungan dan filter data berjalan lancar tanpa error.",
            },
            {
                "Tahap": "2. Tambah Kolom Waktu",
                "Operasi": "Buat kolom jam, hari, bulan, waktu (Pagi/Siang/Sore/Malam), dan penanda akhir pekan",
                "Alasan": "Memudahkan melihat jam ramai dan membagi data lama dan baru saat pengujian.",
            },
            {
                "Tahap": "3. Gabungkan Data Produk",
                "Operasi": "Cocokkan nama produk di transaksi dengan kategori di Products.csv",
                "Alasan": "Supaya pola belanja bisa dilihat per kategori maupun per menu.",
            },
            {
                "Tahap": "4. Perbaiki Salah Ketik",
                "Operasi": "Ubah tampilan 'Ice Houesblend' menjadi 'Ice Houseblend'",
                "Alasan": "Agar tulisan di grafik rapi tanpa mengubah data aslinya.",
            },
            {
                "Tahap": "5. Tandai Transaksi Gratis",
                "Operasi": "Tandai transaksi dengan total Rp 0 yang memakai kartu loyalty",
                "Alasan": "Agar mudah dibedakan dari transaksi berbayar biasa.",
            },
            {
                "Tahap": "6. Pilih Transaksi Lebih dari 1 Item",
                "Operasi": "Ambil struk dengan 2 item untuk analisis pasangan produk",
                "Alasan": "Analisis pasangan butuh minimal 2 barang dalam satu struk.",
            },
            {
                "Tahap": "7. Ubah ke Tabel Ya/Tidak",
                "Operasi": "Ubah daftar belanja menjadi tabel biner (True/False)",
                "Alasan": "Format ini dibutuhkan oleh algoritma Apriori dan FP-Growth.",
            },
        ]
    )
    st.dataframe(prep_steps, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Perbandingan Sebelum vs Sesudah Filter Multi-Item")

    multi_tx = tx_f[tx_f["ParsedItemCount"] >= 2]
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Transaksi Total (Terfilter Global)", f"{len(tx_f):,}")
    b2.metric("Transaksi 1 Item (Dikeluarkan di MBA)", f"{(tx_f['ParsedItemCount'] == 1).sum():,}")
    b3.metric("Transaksi Multi-Item (Basis MBA)", f"{len(multi_tx):,}")
    b4.metric("Rasio Multi-Item", f"{len(multi_tx) / len(tx_f) * 100:.2f}%")

    item_dist = (
        tx_f.groupby("ParsedItemCount", as_index=False)
        .agg(Transaksi=("ReceiptNumber", "count"))
    )
    item_dist["Tipe Keranjang"] = item_dist["ParsedItemCount"].apply(
        lambda x: "1 Item (Single)" if x == 1 else f"{x} Item (Multi)"
    )
    fig_dist = px.bar(
        item_dist,
        x="Tipe Keranjang",
        y="Transaksi",
        text_auto=",",
        color="Tipe Keranjang",
        title="Distribusi Ukuran Keranjang (TotalItem)",
    )
    fig_dist.update_layout(showlegend=False, height=340)
    st.plotly_chart(fig_dist, use_container_width=True)

    with st.expander("Preview Tabel Data Hasil Preparation (10 baris)"):
        st.dataframe(
            tx_f[
                [
                    "ReceiptNumber",
                    "Outlet",
                    "Date",
                    "TimeSlot",
                    "TotalAmount",
                    "PaymentMethod",
                    "IsLoyaltyFree",
                    "ParsedItemCount",
                    "ItemDisplayList",
                    "CategoryUniqueList",
                ]
            ].head(10),
            use_container_width=True,
        )


with tabs[3]:
    st.subheader("Pemodelan Association Rules (Apriori vs FP-Growth)")

    cfg1, cfg2, cfg3 = st.columns([1.2, 1.2, 1.2])
    with cfg1:
        analysis_level = st.radio(
            "Level Analisis Keranjang",
            options=["Kategori Produk", "Item / Produk Spesifik"],
            horizontal=False,
            help=(
                "Kategori Produk menghasilkan pola yang lebih jelas dan sering muncul. "
                "Item Spesifik butuh batas Support kecil karena ada 94 jenis menu."
            ),
        )
    with cfg2:
        algorithm = st.radio(
            "Algoritma Frequent Itemset",
            options=["FP-Growth", "Apriori"],
            horizontal=False,
        )
    with cfg3:
        use_multi_only = st.checkbox(
            "Hanya transaksi multi-item (≥ 2 item)",
            value=True,
            help="Direkomendasikan agar Support merefleksikan proporsi pasangan pada transaksi multi-item.",
        )
        exclude_addon = st.checkbox(
            "Kecualikan kategori 'Add on'",
            value=False,
            help="Berguna jika ingin fokus pada kombinasi menu utama.",
        )

    if analysis_level == "Kategori Produk":
        default_sup = 0.02
        step_sup = 0.005
        max_sup = 0.30
        default_conf = 0.15
        default_lift = 1.00
    else:
        default_sup = 0.0005
        step_sup = 0.0001
        max_sup = 0.01
        default_conf = 0.02
        default_lift = 1.00

    p1, p2, p3 = st.columns(3)
    with p1:
        min_support = st.slider(
            "Min Support",
            min_value=0.0001 if analysis_level != "Kategori Produk" else 0.005,
            max_value=max_sup,
            value=default_sup,
            step=step_sup,
            format="%.4f" if analysis_level != "Kategori Produk" else "%.3f",
        )
    with p2:
        min_confidence = st.slider(
            "Min Confidence",
            min_value=0.01,
            max_value=0.90,
            value=default_conf,
            step=0.01,
            format="%.2f",
        )
    with p3:
        min_lift = st.slider(
            "Min Lift",
            min_value=0.50,
            max_value=5.00,
            value=default_lift,
            step=0.05,
            format="%.2f",
        )

    tx_model = tx_f[tx_f["ParsedItemCount"] >= 2] if use_multi_only else tx_f
    if analysis_level == "Kategori Produk":
        baskets = [
            [c for c in lst if not (exclude_addon and c == "Add on")]
            for lst in tx_model["CategoryUniqueList"].tolist()
        ]
    else:
        addon_keys = set(pr_all.loc[pr_all["Category"] == "Add on", "ProductKeyDisplay"])
        baskets = [
            [item for item in lst if not (exclude_addon and item in addon_keys)]
            for lst in tx_model["ItemDisplayList"].tolist()
        ]

    baskets = [sorted(set(b)) for b in baskets if len(set(b)) >= (2 if use_multi_only else 1)]

    with st.spinner("Menjalankan algoritma Association Rules..."):
        freq_df, rules_df, elapsed_main = run_association_mining(
            baskets=baskets,
            algorithm=algorithm,
            min_support=min_support,
            min_confidence=min_confidence,
            min_lift=min_lift,
            max_len=2,
        )
        other_algo = "Apriori" if algorithm == "FP-Growth" else "FP-Growth"
        if analysis_level == "Kategori Produk":
            _, _, elapsed_other = run_association_mining(
                baskets=baskets,
                algorithm=other_algo,
                min_support=min_support,
                min_confidence=min_confidence,
                min_lift=min_lift,
                max_len=2,
            )
            delta_label = f"{other_algo}: {elapsed_other * 1000:.1f} ms"
        else:
            delta_label = "Mode cepat aktif"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah Keranjang Dianalisis", f"{len(baskets):,}")
    m2.metric("Frequent Itemsets", f"{len(freq_df):,}")
    m3.metric("Association Rules Valid", f"{len(rules_df):,}")
    m4.metric(
        f"Waktu {algorithm}",
        f"{elapsed_main * 1000:.1f} ms",
        delta_label,
    )

    if analysis_level == "Item / Produk Spesifik":
        st.warning(
            "**Catatan Analisis Produk:** Karena terdapat **94** item unik dengan distribusi frekuensi yang sangat merata "
            "(dan maksimal 2 item per struk), pasangan produk spesifik memiliki `support` yang sangat kecil. "
            "Oleh karena itu, gunakan level **Kategori Produk** untuk pola makro yang lebih stabil."
        )

    if rules_df.empty:
        st.warning(
            "Tidak ada association rules yang memenuhi ambang batas saat ini. "
            "Coba turunkan nilai **Min Support**, **Min Confidence**, atau **Min Lift**."
        )
    else:
        st.markdown("### Tabel Association Rules")
        display_cols = [
            "antecedents_str",
            "consequents_str",
            "support",
            "confidence",
            "lift",
            "leverage",
            "conviction",
        ]
        rules_view = rules_df[display_cols].rename(
            columns={
                "antecedents_str": "Antecedent (Jika membeli)",
                "consequents_str": "Consequent (Maka membeli)",
                "support": "Support",
                "confidence": "Confidence",
                "lift": "Lift",
                "leverage": "Leverage",
                "conviction": "Conviction",
            }
        )
        st.dataframe(
            rules_view.style.format(
                {
                    "Support": "{:.4f}",
                    "Confidence": "{:.4f}",
                    "Lift": "{:.4f}",
                    "Leverage": "{:.4f}",
                    "Conviction": "{:.4f}",
                }
            ),
            use_container_width=True,
            height=380,
        )

        csv_bytes = rules_view.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Unduh Tabel Association Rules (CSV)",
            data=csv_bytes,
            file_name=f"association_rules_{analysis_level.lower().replace(' ', '_').replace('/', '_')}.csv",
            mime="text/csv",
        )

    with st.expander("Lihat Frequent Itemsets"):
        if freq_df.empty:
            st.write("Tidak ada frequent itemsets.")
        else:
            f_view = freq_df.copy()
            f_view["itemsets"] = f_view["itemsets"].apply(lambda s: ", ".join(sorted(s)))
            f_view = f_view.sort_values("support", ascending=False).reset_index(drop=True)
            st.dataframe(f_view, use_container_width=True, height=280)


with tabs[4]:
    st.subheader("Evaluasi Grafik dan Uji Konsistensi Pola")

    if rules_df.empty:
        st.info("Atur filter pada Tab **4. Analisis Pola Belanja** sampai muncul minimal 1 pola untuk melihat grafik.")
    else:
        ev1, ev2 = st.columns(2)
        with ev1:
            fig_scatter = px.scatter(
                rules_df,
                x="support",
                y="confidence",
                size="lift",
                color="lift",
                hover_name="rule_label",
                hover_data={"support": ":.4f", "confidence": ":.4f", "lift": ":.4f"},
                color_continuous_scale="Plasma",
                title="Support vs Confidence (Ukuran dan Warna = Lift)",
            )
            fig_scatter.update_layout(height=420)
            st.plotly_chart(fig_scatter, use_container_width=True)

        with ev2:
            top_bar = rules_df.head(15).sort_values("lift", ascending=True)
            fig_bar = px.bar(
                top_bar,
                x="lift",
                y="rule_label",
                orientation="h",
                color="confidence",
                color_continuous_scale="Viridis",
                title="Top 15 Rules Berdasarkan Nilai Lift",
            )
            fig_bar.add_vline(x=1.0, line_dash="dash", line_color="red", annotation_text="Lift = 1.0")
            fig_bar.update_layout(height=420, yaxis_title="")
            st.plotly_chart(fig_bar, use_container_width=True)

        if analysis_level == "Kategori Produk":
            st.markdown("### Matriks Nilai Lift Antar Kategori")
            piv_lift = rules_df.pivot_table(
                index="antecedents_str",
                columns="consequents_str",
                values="lift",
                aggfunc="max",
            )
            fig_lift_hm = px.imshow(
                piv_lift,
                text_auto=".2f",
                color_continuous_scale="Blues",
                aspect="auto",
                labels=dict(x="Consequent", y="Antecedent", color="Lift"),
                title="Heatmap Lift Antar Kategori Produk",
            )
            fig_lift_hm.update_layout(height=400)
            st.plotly_chart(fig_lift_hm, use_container_width=True)

        max_net = min(25, len(rules_df))
        if max_net >= 1:
            fig_net = build_network_figure(rules_df, max_rules=max_net)
            st.plotly_chart(fig_net, use_container_width=True)

    st.divider()
    st.subheader("Uji Konsistensi Waktu (Data Lama vs Data Baru)")
    st.caption(
        "Pengujian dilakukan pada level **Kategori Produk** (transaksi 2 item) dengan membagi data "
        "menjadi 75% awal dan 25% akhir untuk melihat apakah pola belanja tetap sama."
    )

    unique_dates = sorted(tx_f["Date"].dropna().unique())
    if len(unique_dates) >= 8:
        split_idx = int(len(unique_dates) * 0.75)
        cutoff_date = unique_dates[split_idx]
        tx_train = tx_f[(tx_f["Date"] < cutoff_date) & (tx_f["ParsedItemCount"] >= 2)]
        tx_test = tx_f[(tx_f["Date"] >= cutoff_date) & (tx_f["ParsedItemCount"] >= 2)]

        train_baskets = [
            [c for c in lst if not (exclude_addon and c == "Add on")]
            for lst in tx_train["CategoryUniqueList"].tolist()
        ]
        test_baskets = [
            [c for c in lst if not (exclude_addon and c == "Add on")]
            for lst in tx_test["CategoryUniqueList"].tolist()
        ]
        train_baskets = [sorted(set(b)) for b in train_baskets if len(set(b)) >= 2]
        test_baskets = [sorted(set(b)) for b in test_baskets if len(set(b)) >= 2]

        _, train_rules, _ = run_association_mining(
            train_baskets, "FP-Growth", min_support=0.02, min_confidence=0.10, min_lift=0.5, max_len=2
        )
        _, test_rules, _ = run_association_mining(
            test_baskets, "FP-Growth", min_support=0.02, min_confidence=0.10, min_lift=0.5, max_len=2
        )

        if not train_rules.empty and not test_rules.empty:
            merged = train_rules[["rule_label", "support", "confidence", "lift"]].merge(
                test_rules[["rule_label", "support", "confidence", "lift"]],
                on="rule_label",
                suffixes=("_train", "_test"),
            )
            if not merged.empty:
                merged["support_diff"] = (merged["support_test"] - merged["support_train"]).abs()
                merged["lift_diff"] = (merged["lift_test"] - merged["lift_train"]).abs()
                corr_sup = merged["support_train"].corr(merged["support_test"])
                corr_lift = merged["lift_train"].corr(merged["lift_test"])

                v1, v2, v3 = st.columns(3)
                v1.metric("Tanggal Split (Train/Test)", pd.to_datetime(cutoff_date).strftime("%d %b %Y"))
                v2.metric(
                    "Korelasi Support (Train vs Test)",
                    f"{corr_sup:.4f}" if pd.notna(corr_sup) else "-",
                )
                v3.metric(
                    "Korelasi Lift (Train vs Test)",
                    f"{corr_lift:.4f}" if pd.notna(corr_lift) else "-",
                )

                st.dataframe(
                    merged.sort_values("support_train", ascending=False).style.format(
                        {
                            "support_train": "{:.4f}",
                            "support_test": "{:.4f}",
                            "confidence_train": "{:.4f}",
                            "confidence_test": "{:.4f}",
                            "lift_train": "{:.4f}",
                            "lift_test": "{:.4f}",
                            "support_diff": "{:.4f}",
                            "lift_diff": "{:.4f}",
                        }
                    ),
                    use_container_width=True,
                    height=300,
                )
            else:
                st.info("Tidak ada rules yang beririsan pada ambang temporal split saat ini.")
        else:
            st.info("Data train/test terlalu sedikit untuk membentuk rules pada ambang saat ini.")
    else:
        st.info("Rentang tanggal terlalu pendek untuk melakukan temporal train-test split.")


with tabs[5]:
    st.subheader("Pembahasan dan Makna Hasil (BAB IV)")

    top_outlet = tx_f["Outlet"].value_counts().idxmax()
    top_outlet_cnt = int(tx_f["Outlet"].value_counts().max())
    peak_hour = int(tx_f["Hour"].value_counts().idxmax())
    top_pay = tx_f["PaymentMethod"].value_counts().idxmax()
    top_pay_pct = tx_f["PaymentMethod"].value_counts(normalize=True).max() * 100
    multi_pct = (tx_f["ParsedItemCount"] >= 2).mean() * 100

    st.markdown(
        f"""
        Dari data yang dipilih (**{len(tx_f):,}** transaksi, total pendapatan **{format_idr(tx_f['TotalAmount'].sum())}**):
        - **Cabang dan Jam Ramai**: Cabang **{top_outlet}** punya transaksi paling banyak (**{top_outlet_cnt:,}** transaksi),
          dan jam paling ramai sekitar pukul **{peak_hour:02d}:00**.
        - **Cara Bayar Favorit**: **{top_pay}** dipakai sebanyak **{top_pay_pct:.1f}%**, cocok dimanfaatkan untuk promo digital.
        - **Peluang Tambah Penjualan**: Baru **{multi_pct:.1f}%** transaksi yang membeli lebih dari 1 item.
          Artinya masih besar peluang menawarkan paket promo agar pelanggan membeli lebih banyak per struk.
        """
    )

    if not rules_df.empty:
        best_rule = rules_df.iloc[0]
        strong_rules = rules_df[rules_df["lift"] > 1.0]
        st.markdown(
            f"""
            **Pola Belanja Terkuat ({analysis_level}):**
            - Pasangan dengan nilai **Lift** tertinggi: **`{best_rule['antecedents_str']}` → `{best_rule['consequents_str']}`**
              (`Support` = **{best_rule['support']:.4f}**, `Confidence` = **{best_rule['confidence']:.3f}**, `Lift` = **{best_rule['lift']:.3f}**).
            - Jumlah pasangan dengan hubungan positif (`Lift > 1.0`): **{len(strong_rules)}** dari **{len(rules_df)}** pola.
            - **Arti Nilai Lift**: Kalau `Lift > 1`, kedua item memang sering dibeli bareng. Kalau `Lift ≤ 1`,
              pelanggan biasanya hanya memilih salah satu (saling menggantikan).
            """
        )

    st.divider()
    st.subheader("Kesimpulan dan Saran (BAB V)")
    c_k, c_s = st.columns(2)
    with c_k:
        st.markdown(
            """
            **Kesimpulan:**
            1. Data transaksi bersih (tidak ada data kosong atau ganda, dan semua nama menu cocok dengan daftar produk).
            2. Sebagian besar pelanggan hanya membeli 1 item per struk, jadi promo paket sangat berpeluang menaikkan penjualan.
            3. Algoritma **FP-Growth** dan **Apriori** memberi hasil pola yang sama, hanya beda kecepatan prosesnya.
            4. Analisis per **Kategori Produk** lebih mudah dibaca dan lebih stabil dibanding per menu satuan.
            """
        )
    with c_s:
        st.markdown(
            """
            **Saran:**
            1. **Buat Paket Bundling**: Gabungkan kategori yang sering dibeli bareng (misalnya *Coffee* dan *Snacks*)
               terutama saat jam agak sepi.
            2. **Manfaatkan Kartu Loyalty**: Ajak pelanggan yang menukar poin gratis untuk ikut membeli camilan atau tambahan menu.
            3. **Pengembangan Berikutnya**: Jika nanti ada data ID pelanggan dan transaksi lebih dari 2 item,
               analisis bisa ditambah dengan pengelompokan pelanggan (*clustering*).
            """
        )
