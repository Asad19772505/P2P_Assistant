
import io
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# -----------------------------
# App Config
# -----------------------------
st.set_page_config(page_title="P2P Analytics Dashboard", layout="wide")
st.title("📊 Procure-to-Pay (P2P) Analytics Dashboard")

st.caption("Upload your Excel file (with sheets: **Audit data**, **Analytics**, **Vendor Master**) or use the sample preloaded file. "
           "Map your columns once, then the app will compute KPIs, cycle-time charts, and exception reports.")

# -----------------------------
# Helpers
# -----------------------------
DATE_FMT = "%Y-%m-%d"

EXPECTED_AUDIT_COLUMNS = {
    "PR Number": ["PR Number", "Requisition ID", "PR No", "PR number"],
    "PR Date": ["PR Date", "Creation Date", "PR Date / Creation Date"],
    "Requested By": ["Requested By", "Requisitioner Name"],
    "PO Number": ["PO Number", "Purchase Order ID", "PO No", "PO Number (linked Purchase Order)"],
    "PO Date": ["PO Date", "Issue Date"],
    "GRN Number": ["GRN Number", "GRN ID", "GRN Number / ID"],
    "GRN Date": ["GRN Date", "Goods Receipt Date"],
    "Invoice Number": ["Invoice Number", "Invoice ID"],
    "Invoice Date": ["Invoice Date", "Posting Date"],
    "Payment ID": ["Payment ID", "Payment Ref"],
    "Payment Date": ["Payment Date", "Clearing Date"],
    "Vendor ID": ["Vendor ID", "Supplier Code"],
    "Vendor Name": ["Vendor Name", "Supplier Name"],
    "Amount": ["Amount", "Invoice Amount", "PO Amount", "GRN Amount", "Net Amount"]
}

EXPECTED_VENDOR_COLUMNS = {
    "Vendor ID": ["Vendor ID", "Vendor ID / Code", "Code"],
    "Vendor Name": ["Vendor Name", "Legal Name", "Trade Name", "Vendor Name (Legal Name & Trade Name)"],
    "Vendor Type": ["Vendor Type"],
    "Tax ID": ["Tax ID", "NTN", "VAT Number", "Business Registration Number / Tax ID (NTN, GST/VAT)"],
    "CNIC": ["CNIC", "National ID"],
    "Phone": ["Phone", "Phone number", "Contact Phone"],
    "Email": ["Email", "Contact Email"],
    "Status": ["Status", "Active Flag"],
    "Created Date": ["Created Date", "Onboarding Date"],
    "Last Txn Date": ["Last Transaction Date"]
}

def _try_parse_date(x):
    if pd.isna(x):
        return pd.NaT
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        return pd.to_datetime(x)
    # attempt common formats
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            return pd.to_datetime(str(x), format=fmt, errors="raise")
        except Exception:
            continue
    # fallback
    return pd.to_datetime(x, errors="coerce")

def infer_first_row_headers(df: pd.DataFrame) -> pd.DataFrame:
    """
    If the sheet looks like a template where the first few rows contain labels
    (and most columns show 'Unnamed'), attempt to promote a meaningful row to header.
    """
    # Heuristic: pick the first row that contains >=3 non-null and distinct values
    candidate = None
    for i in range(min(10, len(df))):
        row = df.iloc[i]
        non_null = row.dropna()
        if non_null.nunique() >= 3 and (non_null.astype(str) != "Unnamed: 0").all():
            candidate = i
            break
    if candidate is not None:
        df2 = df.copy()
        df2.columns = df2.iloc[candidate].astype(str).str.strip()
        df2 = df2.iloc[candidate+1:].reset_index(drop=True)
        return df2
    return df

def best_match(col: str, candidates: Dict[str, List[str]]):
    col_norm = col.lower().strip()
    best_key, best_score = None, 0
    for target, aliases in candidates.items():
        for a in aliases + [target]:
            a_norm = a.lower().strip()
            score = sum([1 for token in a_norm.split() if token in col_norm])
            if a_norm == col_norm:
                score += 5
            if score > best_score:
                best_key, best_score = target, score
    return best_key, best_score

def auto_map_columns(df: pd.DataFrame, expected: Dict[str, List[str]]) -> Dict[str, Optional[str]]:
    mapping = {k: None for k in expected.keys()}
    for col in df.columns:
        key, score = best_match(str(col), expected)
        if key and (mapping.get(key) is None) and score >= 1:
            mapping[key] = col
    return mapping

def apply_mapping(df: pd.DataFrame, mapping: Dict[str, Optional[str]]) -> pd.DataFrame:
    out = pd.DataFrame()
    for k, col in mapping.items():
        if col in df.columns:
            out[k] = df[col]
        else:
            out[k] = np.nan
    return out

def compute_cycles(audit: pd.DataFrame) -> pd.DataFrame:
    # Parse dates
    for c in ["PR Date", "PO Date", "GRN Date", "Invoice Date", "Payment Date"]:
        if c in audit.columns:
            audit[c] = audit[c].apply(_try_parse_date)
    # Durations in days
    audit["Days: PR→PO"] = (audit["PO Date"] - audit["PR Date"]).dt.days
    audit["Days: PO→GRN"] = (audit["GRN Date"] - audit["PO Date"]).dt.days
    audit["Days: GRN→Inv"] = (audit["Invoice Date"] - audit["GRN Date"]).dt.days
    audit["Days: Inv→Pay"] = (audit["Payment Date"] - audit["Invoice Date"]).dt.days
    audit["Days: PR→Pay"] = (audit["Payment Date"] - audit["PR Date"]).dt.days
    return audit

def exception_reports(audit: pd.DataFrame, thresholds: Dict[str, int]) -> Dict[str, pd.DataFrame]:
    ex = {}
    # Missing link tests
    ex["PR without PO"] = audit[(audit["PR Number"].notna()) & (audit["PO Number"].isna())]
    ex["PO without GRN"] = audit[(audit["PO Number"].notna()) & (audit["GRN Number"].isna())]
    ex["GRN without Invoice"] = audit[(audit["GRN Number"].notna()) & (audit["Invoice Number"].isna())]
    ex["Invoice without Payment"] = audit[(audit["Invoice Number"].notna()) & (audit["Payment Date"].isna())]
    # Cycle time threshold breaches
    for k, days in thresholds.items():
        if k in audit.columns and audit[k].dtype != "O":
            ex[f"Breaches: {k} > {days}d"] = audit[audit[k] > days]
    return ex

def vendor_quality_reports(vendors: pd.DataFrame, audit: pd.DataFrame, dormant_days: int = 180) -> Dict[str, pd.DataFrame]:
    out = {}
    # Duplicate checks (exact)
    for col in ["Vendor Name", "Tax ID", "CNIC", "Phone", "Email"]:
        if col in vendors.columns:
            dup = vendors[vendors[col].notna() & (vendors[col] != "")]
            dup = dup[dup.duplicated(col, keep=False)].sort_values(col)
            if not dup.empty:
                out[f"Duplicates by {col}"] = dup

    # Dormant vendors: no transactions in last N days
    if "Vendor ID" in vendors.columns and "Vendor ID" in audit.columns and "Invoice Date" in audit.columns:
        audit["Invoice Date"] = audit["Invoice Date"].apply(_try_parse_date)
        last_date = pd.to_datetime("today").normalize()
        recent_cutoff = last_date - pd.Timedelta(days=dormant_days)
        txn_last = audit.dropna(subset=["Vendor ID"]).groupby("Vendor ID")["Invoice Date"].max().rename("Last Txn Date")
        merged = vendors.merge(txn_last, on="Vendor ID", how="left")
        dormant = merged[(merged["Last Txn Date"].isna()) | (merged["Last Txn Date"] < recent_cutoff)]
        out[f"Dormant vendors (>{dormant_days}d)"] = dormant

    return out

def kpi_summary(audit: pd.DataFrame) -> pd.DataFrame:
    def _safe_mean(s):
        s = s.dropna()
        return round(float(s.mean()), 1) if len(s) else np.nan

    total_pr = audit["PR Number"].notna().sum() if "PR Number" in audit.columns else np.nan
    total_po = audit["PO Number"].notna().sum() if "PO Number" in audit.columns else np.nan
    total_grn = audit["GRN Number"].notna().sum() if "GRN Number" in audit.columns else np.nan
    total_inv = audit["Invoice Number"].notna().sum() if "Invoice Number" in audit.columns else np.nan
    total_pay = audit["Payment Date"].notna().sum() if "Payment Date" in audit.columns else np.nan

    spend = audit["Amount"].sum(skipna=True) if "Amount" in audit.columns else np.nan

    data = {
        "Metric": [
            "PR count", "PO count", "GRN count", "Invoice count", "Payments made",
            "Avg days PR→PO", "Avg days PO→GRN", "Avg days GRN→Inv", "Avg days Inv→Pay", "Avg days PR→Pay",
            "Total Spend"
        ],
        "Value": [
            total_pr, total_po, total_grn, total_inv, total_pay,
            _safe_mean(audit.get("Days: PR→PO", pd.Series(dtype=float))),
            _safe_mean(audit.get("Days: PO→GRN", pd.Series(dtype=float))),
            _safe_mean(audit.get("Days: GRN→Inv", pd.Series(dtype=float))),
            _safe_mean(audit.get("Days: Inv→Pay", pd.Series(dtype=float))),
            _safe_mean(audit.get("Days: PR→Pay", pd.Series(dtype=float))),
            spend
        ]
    }
    return pd.DataFrame(data)

def save_excel_report(kpis: pd.DataFrame, exceptions: Dict[str, pd.DataFrame], vendors: Dict[str, pd.DataFrame]) -> bytes:
    with pd.ExcelWriter(io.BytesIO(), engine="openpyxl") as writer:
        kpis.to_excel(writer, sheet_name="KPIs", index=False)
        for name, df in exceptions.items():
            # Limit sheet name to Excel's 31 char max
            sheet = name[:31] if name else "Sheet"
            df.to_excel(writer, sheet_name=sheet, index=False)
        for name, df in vendors.items():
            sheet = (f"V_{name}")[:31]
            df.to_excel(writer, sheet_name=sheet, index=False)
        # Return bytes
        writer._save()  # flush
        data = writer.book
    return writer.path.getvalue() if hasattr(writer, "path") else writer._handles.handle.getvalue()

# -----------------------------
# Data Ingestion
# -----------------------------
with st.sidebar:
    st.header("Settings")
    pr_po_threshold = st.number_input("Threshold: PR→PO (days)", 0, 120, 15)
    po_grn_threshold = st.number_input("Threshold: PO→GRN (days)", 0, 120, 7)
    grn_inv_threshold = st.number_input("Threshold: GRN→Invoice (days)", 0, 120, 5)
    inv_pay_threshold = st.number_input("Threshold: Invoice→Payment (days)", 0, 365, 30)
    dormant_days = st.number_input("Dormant vendor: days with no txn", 30, 730, 180, step=10)

    uploaded = st.file_uploader("Upload Excel (.xlsx)", type=["xlsx"])

# Try to read default sample from current directory if exists
def load_excel(xls_file):
    try:
        xls = pd.ExcelFile(xls_file)
        sheets = {s: pd.read_excel(xls, s) for s in xls.sheet_names}
        # Try to fix headers if template-like
        for s in sheets:
            sheets[s] = infer_first_row_headers(sheets[s])
        return sheets
    except Exception as e:
        st.error(f"Failed to read Excel: {e}")
        return None

sheets = None
if uploaded is not None:
    sheets = load_excel(uploaded)
else:
    # Fallback to default file path if present
    default_path = "Data Analytics.xlsx"
    if os.path.exists(default_path):
        sheets = load_excel(default_path)

if not sheets:
    st.warning("Please upload an Excel file to proceed.")
    st.stop()

audit_raw = sheets.get("Audit data") or sheets.get("Audit") or sheets.get("Transactions")
vendor_raw = sheets.get("Vendor Master") or sheets.get("Vendors")

if audit_raw is None:
    st.error("Missing 'Audit data' sheet.")
    st.stop()

st.subheader("Step 1 — Column Mapping")

# Auto-map columns; allow user to adjust
auto_map_audit = auto_map_columns(audit_raw, EXPECTED_AUDIT_COLUMNS)
with st.expander("Audit data: map columns", expanded=True):
    mapped_audit = {}
    for k in EXPECTED_AUDIT_COLUMNS.keys():
        options = [None] + list(audit_raw.columns.astype(str))
        default = auto_map_audit.get(k)
        mapped_audit[k] = st.selectbox(f"{k}", options, index=options.index(default) if default in options else 0, key=f"a_{k}")
    audit = apply_mapping(audit_raw, mapped_audit)

if vendor_raw is not None:
    auto_map_vendor = auto_map_columns(vendor_raw, EXPECTED_VENDOR_COLUMNS)
    with st.expander("Vendor Master: map columns", expanded=False):
        mapped_vendor = {}
        for k in EXPECTED_VENDOR_COLUMNS.keys():
            options = [None] + list(vendor_raw.columns.astype(str))
            default = auto_map_vendor.get(k)
            mapped_vendor[k] = st.selectbox(f"{k}", options, index=options.index(default) if default in options else 0, key=f"v_{k}")
        vendors = apply_mapping(vendor_raw, mapped_vendor)
else:
    vendors = pd.DataFrame(columns=list(EXPECTED_VENDOR_COLUMNS.keys()))
    st.info("No 'Vendor Master' sheet found — vendor tests will be limited.")

# Compute cycles and KPIs
audit = compute_cycles(audit)
thresholds = {
    "Days: PR→PO": pr_po_threshold,
    "Days: PO→GRN": po_grn_threshold,
    "Days: GRN→Inv": grn_inv_threshold,
    "Days: Inv→Pay": inv_pay_threshold
}
exceptions = exception_reports(audit, thresholds)
vendor_tests = vendor_quality_reports(vendors, audit, dormant_days=dormant_days)
kpis = kpi_summary(audit)

# -----------------------------
# KPI Tiles
# -----------------------------
st.subheader("Step 2 — KPIs")
kpi_cols = st.columns(5)
labels = ["PR count", "PO count", "GRN count", "Invoice count", "Payments made"]
for i, lab in enumerate(labels):
    with kpi_cols[i]:
        val = kpis.loc[kpis["Metric"] == lab, "Value"]
        st.metric(lab, f"{int(val.iloc[0]) if not val.empty and pd.notna(val.iloc[0]) else 0}")

st.dataframe(kpis)

# -----------------------------
# Visuals
# -----------------------------
st.subheader("Step 3 — Visualizations")

# Cycle time distributions
cycle_cols = ["Days: PR→PO", "Days: PO→GRN", "Days: GRN→Inv", "Days: Inv→Pay", "Days: PR→Pay"]
for c in cycle_cols:
    if c in audit.columns and audit[c].notna().any():
        fig = px.histogram(audit, x=c, nbins=30, title=f"Distribution of {c}")
        st.plotly_chart(fig, use_container_width=True)

# Funnel view of process completion counts
counts = {
    "PR": audit["PR Number"].notna().sum() if "PR Number" in audit.columns else 0,
    "PO": audit["PO Number"].notna().sum() if "PO Number" in audit.columns else 0,
    "GRN": audit["GRN Number"].notna().sum() if "GRN Number" in audit.columns else 0,
    "Invoice": audit["Invoice Number"].notna().sum() if "Invoice Number" in audit.columns else 0,
    "Payment": audit["Payment Date"].notna().sum() if "Payment Date" in audit.columns else 0,
}
funnel_df = pd.DataFrame({"Stage": list(counts.keys()), "Count": list(counts.values())})
fig_funnel = px.funnel(funnel_df, x="Count", y="Stage", title="Process Funnel (Count by Stage)")
st.plotly_chart(fig_funnel, use_container_width=True)

# Top vendors by spend
if "Vendor Name" in audit.columns and "Amount" in audit.columns:
    topn = st.slider("Top N vendors by spend", 5, 50, 10, step=5)
    top_spend = (audit.dropna(subset=["Vendor Name", "Amount"])
                      .groupby("Vendor Name")["Amount"].sum()
                      .sort_values(ascending=False).head(topn).reset_index())
    fig_top = px.bar(top_spend, x="Vendor Name", y="Amount", title="Top Vendors by Spend")
    st.plotly_chart(fig_top, use_container_width=True)

# -----------------------------
# Exceptions & Vendor Tests
# -----------------------------
st.subheader("Step 4 — Exception Reports")

for name, df in exceptions.items():
    st.markdown(f"**{name}**  \nRows: {len(df)}")
    st.dataframe(df.head(500))

st.subheader("Step 5 — Vendor Quality Checks")
if vendor_tests:
    for name, df in vendor_tests.items():
        st.markdown(f"**{name}**  \nRows: {len(df)}")
        st.dataframe(df.head(500))
else:
    st.write("No vendor tests available.")

# -----------------------------
# Export
# -----------------------------
st.subheader("Step 6 — Export Reports")
if st.button("📥 Download Excel Report", type="primary"):
    try:
        data = save_excel_report(kpis, exceptions, vendor_tests)
        st.download_button("Save P2P_Report.xlsx", data=data, file_name="P2P_Analytics_Report.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    except Exception as e:
        st.error(f"Failed to build report: {e}")

st.caption("Tip: Save your column mapping by keeping column names consistent in future exports; then the auto-mapper will work without manual changes.")
