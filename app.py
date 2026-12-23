import random
import re
import string
import requests
import numpy as np
import pandas as pd
import streamlit as st
import hashlib
import os
import secrets
import sqlite3
from datetime import datetime
from pathlib import Path
import streamlit as st
try:
    from dotenv import load_dotenv

    app_dir = Path(__file__).resolve().parent
    env_file = app_dir / ".env"
    if not env_file.is_file():
        nested_env_file = app_dir / "expense_auditor" / ".env"
        if nested_env_file.is_file():
            env_file = nested_env_file
        else:
            env_file = None
    load_dotenv(dotenv_path=env_file)
except ImportError:
    pass

try:
    from google import genai
except ImportError:
    genai = None
gemini_api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
client = genai.Client(api_key=gemini_api_key) if gemini_api_key and genai else None
try:
    from serpapi import GoogleSearch
except ImportError:
    GoogleSearch = None


def get_secret(name: str, default: str = "") -> str:
    val = (os.getenv(name) or "").strip()
    if val:
        return val
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return default

from supabase import create_client
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, r2_score

st.set_page_config(page_title="AuditFlow | Financial Intelligence SaaS", page_icon="📊", layout="wide")

# --- 1. THEME & DASHBOARD STYLING ---
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0b1120 0%, #172554 48%, #0f766e 100%);
        color: #f8fafc;
    }
    [data-testid="stSidebar"] {
        background: rgba(11, 17, 32, 0.94);
        border-right: 1px solid rgba(255, 255, 255, 0.12);
    }
    .brand-banner {
        background: linear-gradient(120deg, #0284c7 0%, #4f46e5 52%, #0d9488 100%);
        padding: 24px 28px;
        border-radius: 18px;
        color: #ffffff;
        box-shadow: 0 12px 28px rgba(0, 0, 0, 0.28);
        margin-bottom: 18px;
    }
    .brand-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 8px;
    }
    .brand-banner h1 { margin: 0 0 6px 0; font-size: 1.85rem; color: #ffffff; }
    .brand-banner p { margin: 0; font-size: 0.98rem; opacity: 0.95; max-width: 820px; }
    .feature-card {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-radius: 14px;
        padding: 16px 18px;
        height: 100%;
    }
    .feature-card h4 { margin: 0 0 6px 0; color: #38bdf8; }
    .feature-card p { margin: 0; font-size: 0.9rem; color: #e2e8f0; }
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.09);
        border: 1px solid rgba(255, 255, 255, 0.18);
        padding: 14px 16px;
        border-radius: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- 2. SUPABASE & DATA HELPERS ---
@st.cache_resource


def get_supabase():
    def _read_val(key: str) -> str:
        env_val = os.getenv(key, "").strip()
        if env_val:
            return env_val
        try:
            return str(st.secrets[key]).strip()
        except Exception:
            return ""

    url = _read_val("SUPABASE_URL")
    key = _read_val("SUPABASE_KEY")
    if not url or not key:
        st.error("Missing SUPABASE_URL or SUPABASE_KEY. Add them to .env or environment variables.")
        st.stop()
    return create_client(url, key)

def generate_default_id():
    suffix = "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
    return f"AF-{suffix}"


def apply_session_token(sb):
    token = st.session_state.get("access_token")
    if token:
        sb.postgrest.auth(token)


def get_profile(sb, user_id):
    try:
        apply_session_token(sb)
        res = sb.table("profiles").select("*").eq("id", user_id).execute()
        if res.data:
            return res.data[0]
    except Exception:
        pass
    return {}


def fetch_user_transactions(sb, user_id):
    try:
        apply_session_token(sb)
        res = sb.table("transactions").select("*").eq("user_id", user_id).execute()
        return pd.DataFrame(res.data) if res.data else pd.DataFrame()
    except Exception as e:
        st.warning(f"Could not load transactions: {e}")
        return pd.DataFrame()


def fetch_user_branches(sb, user_id):
    try:
        apply_session_token(sb)
        res = (
            sb.table("branches")
            .select("name, stage, growth_target")
            .eq("user_id", user_id)
            .order("created_at")
            .execute()
        )
        if res.data:
            return res.data
    except Exception:
        pass
    return [{"name": "Main Venture", "stage": "Growing", "growth_target": 500000.0}]


@st.cache_data(ttl=3600)
def get_exchange_rates(base_currency="USD"):
    try:
        r = requests.get(f"https://open.er-api.com/v6/latest/{base_currency}", timeout=6)
        data = r.json()
        if data.get("result") == "success":
            return data["rates"], True
    except Exception:
        pass
    fallback = {"USD": 1.0, "NGN": 1550.0, "EUR": 0.92, "GBP": 0.79, "CAD": 1.38, "GHS": 15.8}
    base_val = fallback.get(base_currency, 1.0)
    return {k: v / base_val for k, v in fallback.items()}, False


sb = get_supabase()

# --- 3. AUTHENTICATION (CUSTOM USER ID + LOGIN) ---
if "user" not in st.session_state:
    st.session_state["user"] = None
if "access_token" not in st.session_state:
    st.session_state["access_token"] = None
if "suggested_id" not in st.session_state:
    st.session_state["suggested_id"] = generate_default_id()

if st.session_state["user"] is None:
    st.markdown(
        """
        <div class="brand-banner">
            <div class="brand-badge">MULTI-BRANCH FINANCIAL INTELLIGENCE SAAS</div>
            <h1>AuditFlow</h1>
            <p>An all-in-one cash-flow auditing, multi-branch business growth, and machine learning forecasting platform built for founders, analysts, and growing ventures.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_login, tab_register = st.tabs(["Login", "Create Account (Choose Your ID)"])

    with tab_login:
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Login", type="primary"):
                try:
                    auth_res = sb.auth.sign_in_with_password({"email": email, "password": password})
                    st.session_state["user"] = auth_res.user
                    st.session_state["access_token"] = auth_res.session.access_token
                    st.rerun()
                except Exception as e:
                    st.error(f"Login failed: {e}")

    with tab_register:
        c1, c2 = st.columns([3, 1])
        with c2:
            st.write("")
            st.write("")
            if st.button("New Random ID"):
                st.session_state["suggested_id"] = generate_default_id()
                st.rerun()
        with c1:
            custom_id = st.text_input(
                "Create Your Own AuditFlow ID",
                value=st.session_state["suggested_id"],
            ).strip().upper()

        with st.form("register_form"):
            full_name = st.text_input("Full Name")
            reg_email = st.text_input("Email Address")
            reg_password = st.text_input("Create Password (min 6 chars)", type="password")
            if st.form_submit_button("Create Account", type="primary"):
                if len(custom_id) < 3:
                    st.error("Please enter an ID with at least 3 characters.")
                else:
                    try:
                        sb.auth.sign_up(
                            {
                                "email": reg_email,
                                "password": reg_password,
                                "options": {"data": {"custom_user_id": custom_id, "full_name": full_name}},
                            }
                        )
                        st.success(f"Account created with ID **{custom_id}**! Switch to Login to enter.")
                    except Exception as e:
                        st.error(f"Registration failed: {e}")
    st.stop()

# --- 4. LOAD USER, BRANCHES & TRANSACTIONS ---
user = st.session_state["user"]
uid = user.id
meta = getattr(user, "user_metadata", {}) or {}
profile = get_profile(sb, uid)
display_id = profile.get("custom_user_id") or meta.get("custom_user_id") or f"AF-{str(uid)[:6].upper()}"
role = profile.get("role", "free")

branch_records = fetch_user_branches(sb, uid)
branch_map = {b["name"]: b for b in branch_records}
branch_names = list(branch_map.keys())
tx_df = fetch_user_transactions(sb, uid)

# --- 5. SIDEBAR NAVIGATION MENU (SEPARATE TABS FOR DASHBOARD, TOOLS & EACH BRANCH) ---
with st.sidebar:
    st.markdown(f"## 📊 AuditFlow")
    st.caption(f"ID: **{display_id}** · Plan: **{role.upper()}**")
    st.divider()

    core_pages = [
        "🏠 Executive Overview",
        "➕ Launch New Branch",
        "🤖 ML & Forecasting Studio",
        "🧮 Calculator & FX Exchange",
    ]
    branch_pages = [f"🏢 Branch: {name}" for name in branch_names]

    selected_menu = st.radio(
        "NAVIGATION MENU",
        core_pages + branch_pages,
        label_visibility="visible",
    )

    st.divider()
vip_link = (os.getenv("VIP_PAYMENT_LINK") or "").strip()
if not vip_link:
    try:
        vip_link = str(st.secrets.get("VIP_PAYMENT_LINK", "")).strip()
    except Exception:
        vip_link = ""

vip_url = (os.getenv("VIP_PAYMENT_LINK") or "").strip()
if vip_url:
    st.link_button("Upgrade to VIP", vip_url, width="stretch")

    if st.button("🚪 Sign Out", type="primary", width="stretch"):
        try:
            sb.auth.sign_out()
        except Exception:
            pass
        st.session_state["user"] = None
        st.session_state["access_token"] = None
        st.rerun()

# --- 6. PAGE ROUTING ---

# === PAGE 1: EXECUTIVE OVERVIEW (EXPLAINS AUDITFLOW + CLEAN SUMMARY) ===
if selected_menu == "🏠 Executive Overview":
    st.markdown(
        f"""
        <div class="brand-banner">
            <div class="brand-badge">AUDITFLOW FINANCIAL INTELLIGENCE PLATFORM</div>
            <h1>Welcome back, {display_id}</h1>
            <p>AuditFlow is a multi-branch financial auditing and business growth workspace. Track revenue and expenses across every venture, forecast cash flow with machine learning, and convert currencies in real time.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Platform Identity Pillars
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.markdown(
            '<div class="feature-card"><h4>🏢 Multi-Branch Workspaces</h4><p>Isolate each store, side hustle, or business unit in its own sidebar menu tab with dedicated growth goals.</p></div>',
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            '<div class="feature-card"><h4>📑 Real-Time Cash Auditing</h4><p>Monitor income, expenses, net margins, and spending pace across all your ventures at a glance.</p></div>',
            unsafe_allow_html=True,
        )
    with p3:
        st.markdown(
            '<div class="feature-card"><h4>🤖 Predictive ML Studio</h4><p>Run Time Series, Regression, and Classification models on branch records or uploaded spreadsheets.</p></div>',
            unsafe_allow_html=True,
        )
    with p4:
        st.markdown(
            '<div class="feature-card"><h4>💱 Global Finance Toolkit</h4><p>Built-in financial calculator and live multi-currency exchange rates for cross-border operations.</p></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.subheader("Portfolio Snapshot Across All Branches")

    if tx_df.empty:
        st.info("No transactions recorded yet. Select a **Branch** in the left menu to log your first entry, or click **Launch New Branch**.")
    else:
        df = tx_df.copy()
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
        t_col = df["type"].astype(str).str.lower() if "type" in df.columns else pd.Series(dtype=str)

        total_inc = df.loc[t_col == "income", "amount"].sum() if not t_col.empty else df.loc[df["amount"] > 0, "amount"].sum()
        total_exp = df.loc[t_col == "expense", "amount"].sum() if not t_col.empty else df.loc[df["amount"] < 0, "amount"].abs().sum()
        net_flow = total_inc - total_exp

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Active Branches", f"{len(branch_names)}")
        k2.metric("Portfolio Revenue", f"{total_inc:,.2f}")
        k3.metric("Portfolio Expenses", f"{total_exp:,.2f}")
        k4.metric("Net Portfolio Profit", f"{net_flow:,.2f}")

        if "branch_name" in df.columns:
            st.subheader("Performance by Branch")
            branch_summary = df.groupby("branch_name")["amount"].sum().sort_values(ascending=False)
            st.bar_chart(branch_summary, height=280)

# === PAGE 2: LAUNCH NEW BRANCH ===
elif selected_menu == "➕ Launch New Branch":
    st.markdown(
        """
        <div class="brand-banner">
            <div class="brand-badge">BUSINESS EXPANSION</div>
            <h1>Launch a New Business Branch</h1>
            <p>Create a dedicated workspace for a new store, client line, or venture. Once created, it appears as its own tab in the left navigation menu.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("create_branch_page_form", clear_on_submit=True):
        b_name = st.text_input("Branch / Business Name", placeholder="e.g. Victoria Island Studio")
        b_stage = st.selectbox("Current Growth Stage", ["Starting", "Growing", "Scaling"])
        b_target = st.number_input("Revenue Growth Target", min_value=1000.0, value=500000.0, step=10000.0)
        if st.form_submit_button("Create Branch Tab", type="primary"):
            clean_name = b_name.strip()
            if len(clean_name) < 2:
                st.warning("Branch name must be at least 2 characters.")
            else:
                try:
                    apply_session_token(sb)
                    sb.table("branches").insert(
                        {
                            "user_id": uid,
                            "name": clean_name,
                            "stage": b_stage,
                            "growth_target": float(b_target),
                        }
                    ).execute()
                    st.success(f"**{clean_name}** created! Click **🏢 Branch: {clean_name}** in the left menu to open it.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not create branch: {e}")

# === PAGE 3: INDIVIDUAL BRANCH WORKSPACE ===
elif selected_menu.startswith("🏢 Branch: "):
    active_branch = selected_menu.replace("🏢 Branch: ", "", 1)
    b_info = branch_map.get(active_branch, {"stage": "Growing", "growth_target": 500000.0})
    target = float(b_info.get("growth_target") or 500000.0)
    stage = b_info.get("stage") or "Growing"

    st.markdown(
        f"""
        <div class="brand-banner">
            <div class="brand-badge">BRANCH WORKSPACE · {stage.upper()}</div>
            <h1>{active_branch}</h1>
            <p>Dedicated ledger, cash-flow metrics, and growth target tracker for {active_branch}.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Filter transactions strictly to this branch
    if not tx_df.empty and "branch_name" in tx_df.columns:
        b_df = tx_df[tx_df["branch_name"] == active_branch].copy()
    else:
        b_df = pd.DataFrame()

    # Log transaction directly inside this branch tab
    with st.expander(f"➕ Record Income or Expense for {active_branch}", expanded=b_df.empty):
        with st.form("branch_tx_form", clear_on_submit=True):
            f1, f2, f3, f4 = st.columns(4)
            tx_type = f1.selectbox("Type", ["income", "expense"])
            tx_cat = f2.selectbox("Category", ["Sales/Revenue", "Inventory", "Marketing", "Rent/Bills", "Transport", "Staff/Ops", "Other"])
            tx_amt = f3.number_input("Amount", min_value=0.0, step=100.0)
            tx_note = f4.text_input("Note", placeholder="e.g. Weekend product sales")
            if st.form_submit_button("Save to Branch", type="primary"):
                try:
                    apply_session_token(sb)
                    sb.table("transactions").insert(
                        {
                            "user_id": uid,
                            "branch_name": active_branch,
                            "type": tx_type,
                            "category": tx_cat,
                            "amount": float(tx_amt),
                            "description": tx_note,
                        }
                    ).execute()
                    st.success("Transaction recorded!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not save entry: {e}")

    if b_df.empty:
        st.info(f"No transactions logged in **{active_branch}** yet. Use the form above to add revenue or expenses.")
    else:
        b_df["amount"] = pd.to_numeric(b_df["amount"], errors="coerce").fillna(0.0)
        t_col = b_df["type"].astype(str).str.lower()
        rev = b_df.loc[t_col == "income", "amount"].sum()
        cost = b_df.loc[t_col == "expense", "amount"].sum()
        profit = rev - cost
        goal_pct = min(max(rev / target, 0.0), 1.0) if target > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Branch Revenue", f"{rev:,.2f}")
        m2.metric("Branch Expenses", f"{cost:,.2f}")
        m3.metric("Net Branch Profit", f"{profit:,.2f}", delta=f"{(profit/rev*100):.1f}% margin" if rev > 0 else "0.0%")
        m4.metric("Growth Target", f"{target:,.2f}")

        st.progress(goal_pct, text=f"Revenue Goal Progress: {goal_pct * 100:.1f}% of {target:,.2f}")

        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Category Breakdown")
            st.bar_chart(b_df.groupby("category")["amount"].sum().sort_values(ascending=False), height=280)
        with c_right:
            st.subheader("Cumulative Cash Trend")
            signed = np.where(t_col == "expense", -b_df["amount"], b_df["amount"])
            st.area_chart(pd.Series(signed).cumsum().reset_index(drop=True), height=280)

        st.subheader(f"{active_branch} Ledger")
        st.dataframe(b_df, width="stretch")

# === PAGE 4: ML & FORECASTING STUDIO ===
elif selected_menu == "🤖 ML & Forecasting Studio":
    st.markdown(
        """
        <div class="brand-banner">
            <div class="brand-badge">DATA SCIENCE & PREDICTIVE ANALYTICS</div>
            <h1>ML & Forecasting Studio</h1>
            <p>Run Time Series forecasting, Regression, and Classification on your AuditFlow transactions or an uploaded CSV/Excel file.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    source = st.radio("Dataset Source", ["All AuditFlow Transactions", "Upload CSV / Excel"], horizontal=True)
    ml_df = tx_df.copy() if source == "All AuditFlow Transactions" else pd.DataFrame()
    if source == "Upload CSV / Excel":
        up = st.file_uploader("Upload CSV or XLSX", type=["csv", "xlsx"])
        if up is not None:
            ml_df = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)

    if ml_df.empty or len(ml_df) < 5:
        st.warning("Need at least 5 rows of data to train models.")
    else:
        num_cols = ml_df.select_dtypes(include=[np.number]).columns.tolist()
        all_cols = ml_df.columns.tolist()
        task = st.selectbox("Select Model Type", ["Time Series Forecast", "Regression", "Classification"])

        if task == "Time Series Forecast" and num_cols:
            col = st.selectbox("Numeric Column", num_cols)
            steps = st.slider("Forecast Steps", 3, 30, 7)
            y = pd.to_numeric(ml_df[col], errors="coerce").dropna().values
            if len(y) >= 4:
                model = LinearRegression().fit(np.arange(len(y)).reshape(-1, 1), y)
                preds = model.predict(np.arange(len(y), len(y) + steps).reshape(-1, 1))
                chart_df = pd.concat(
                    [pd.DataFrame({"Actual": y, "Forecast": [np.nan] * len(y)}), pd.DataFrame({"Actual": [np.nan] * steps, "Forecast": preds})],
                    ignore_index=True,
                )
                st.line_chart(chart_df, height=300)
                st.success(f"Next step forecast for **{col}**: **{preds[0]:,.2f}**")

        elif task == "Regression" and len(num_cols) >= 2:
            target_c = st.selectbox("Target Column", num_cols)
            feats = st.multiselect("Features", [c for c in num_cols if c != target_c], default=[c for c in num_cols if c != target_c][:2])
            if feats and st.button("Train Regression", type="primary"):
                clean = ml_df[feats + [target_c]].dropna()
                reg = LinearRegression().fit(clean[feats], clean[target_c])
                preds = reg.predict(clean[feats])
                st.metric("R² Score", f"{r2_score(clean[target_c], preds):.3f}")
                st.line_chart(pd.DataFrame({"Actual": clean[target_c].values, "Predicted": preds}), height=280)

        elif task == "Classification":
            cats = [c for c in all_cols if 2 <= ml_df[c].nunique() <= 15]
            if cats and num_cols:
                t_cls = st.selectbox("Target Class", cats)
                f_cls = st.multiselect("Numeric Features", [c for c in num_cols if c != t_cls], default=[c for c in num_cols if c != t_cls][:2])
                if f_cls and st.button("Train Classifier", type="primary"):
                    clean = ml_df[f_cls + [t_cls]].dropna()
                    if clean[t_cls].nunique() >= 2:
                        clf = LogisticRegression(max_iter=500).fit(clean[f_cls], clean[t_cls].astype(str))
                        preds = clf.predict(clean[f_cls])
                        st.metric("Accuracy", f"{accuracy_score(clean[t_cls].astype(str), preds) * 100:.1f}%")

# === PAGE 5: CALCULATOR & CURRENCY EXCHANGE ===
elif selected_menu == "🧮 Calculator & FX Exchange":
    st.markdown(
        """
        <div class="brand-banner">
            <div class="brand-badge">FINANCIAL UTILITIES</div>
            <h1>Calculator & Live Currency Exchange</h1>
            <p>Perform quick margin math and convert between NGN, USD, EUR, GBP, and regional currencies.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Calculator")
        n1 = st.number_input("First Value", value=1000.0, step=50.0)
        op = st.selectbox("Operation", ["+", "-", "×", "÷", "% of First"])
        n2 = st.number_input("Second Value", value=10.0, step=5.0)
        res = n1 + n2 if op == "+" else n1 - n2 if op == "-" else n1 * n2 if op == "×" else (n1 / n2 if n2 != 0 else np.nan) if op == "÷" else (n1 * n2 / 100.0)
        st.metric("Result", f"{res:,.4f}" if not np.isnan(res) else "Cannot divide by 0")

    with col2:
        st.subheader("Currency Exchange")
        curr_list = ["USD", "NGN", "EUR", "GBP", "CAD", "GHS", "KES", "ZAR"]
        amt = st.number_input("Amount", min_value=0.0, value=100.0, step=10.0)
        c_a, c_b = st.columns(2)
        f_cur = c_a.selectbox("From", curr_list, index=0)
        t_cur = c_b.selectbox("To", curr_list, index=1)
        rates, live = get_exchange_rates(f_cur)
        rate = rates.get(t_cur, 1.0)
        st.metric(f"Converted ({t_cur})", f"{amt * rate:,.2f} {t_cur}", delta=f"1 {f_cur} = {rate:,.4f} {t_cur}")
        st.caption("Rates by [Exchange Rate API](https://www.exchangerate-api.com)" if live else "Offline backup rates")



st.set_page_config(page_title="Smart Price & Decision App", page_icon="🧭", layout="wide")

DB_PATH = "app_data.db"


# ==========================================
# 1. DATABASE SETUP (USERS, SESSIONS, WORKSPACE, PRICES)
# ==========================================
def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            display_name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT DEFAULT 'user',
            created_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS user_workspaces (
            user_id INTEGER PRIMARY KEY,
            draft_item TEXT DEFAULT '',
            draft_location TEXT DEFAULT '',
            draft_notes TEXT DEFAULT '',
            last_tab TEXT DEFAULT 'Price & Price-Drop Finder',
            updated_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS price_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            item_query TEXT NOT NULL,
            location_query TEXT NOT NULL,
            source_name TEXT NOT NULL,
            price_num REAL,
            price_raw TEXT NOT NULL,
            link TEXT,
            checked_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def create_user(email: str, display_name: str, password: str):
    email_clean = email.strip().lower()
    name_clean = display_name.strip() or email_clean.split("@")[0]
    conn = get_conn()
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO users (email, display_name, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (email_clean, name_clean, hash_password(password), datetime.utcnow().isoformat()),
        )
        user_id = cur.lastrowid
        cur.execute(
            "INSERT OR IGNORE INTO user_workspaces (user_id, updated_at) VALUES (?, ?)",
            (user_id, datetime.utcnow().isoformat()),
        )
        conn.commit()
        return True, "Account created."
    except sqlite3.IntegrityError:
        return False, "An account with that email already exists. Please sign in."
    finally:
        conn.close()


def authenticate_user(email: str, password: str):
    email_clean = email.strip().lower()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, email, display_name, role FROM users WHERE email = ? AND password_hash = ?",
        (email_clean, hash_password(password)),
    )
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(24)
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
        (token, user_id, datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()
    return token


def get_user_by_token(token: str):
    if not token:
        return None
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT u.id, u.email, u.display_name, u.role
        FROM sessions s
        JOIN users u ON u.id = s.user_id
        WHERE s.token = ?
        """,
        (token,),
    )
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def delete_session(token: str):
    if not token:
        return
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM sessions WHERE token = ?", (token,))
    conn.commit()
    conn.close()


def load_workspace(user_id: int) -> dict:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT draft_item, draft_location, draft_notes, last_tab FROM user_workspaces WHERE user_id = ?",
        (user_id,),
    )
    row = cur.fetchone()
    conn.close()
    if row:
        return dict(row)
    return {
        "draft_item": "",
        "draft_location": "",
        "draft_notes": "",
        "last_tab": "Price & Price-Drop Finder",
    }


def save_workspace(user_id: int, draft_item: str, draft_location: str, draft_notes: str, last_tab: str):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO user_workspaces (user_id, draft_item, draft_location, draft_notes, last_tab, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET
            draft_item = excluded.draft_item,
            draft_location = excluded.draft_location,
            draft_notes = excluded.draft_notes,
            last_tab = excluded.last_tab,
            updated_at = excluded.updated_at
        """,
        (user_id, draft_item, draft_location, draft_notes, last_tab, datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()


def parse_price(price_str: str):
    if not price_str:
        return None
    cleaned = "".join(ch for ch in price_str if ch.isdigit() or ch == ".")
    try:
        return float(cleaned) if cleaned else None
    except ValueError:
        return None


def _extract_price_from_text(text: str) -> str:
    match = re.search(
        r"(?:₦|NGN|USD|\$|£|€|KES|GHS|ZAR|CAD|AUD)\s?\d[\d,]*(?:\.\d{1,2})?",
        str(text or ""),
        flags=re.IGNORECASE,
    )
    return match.group(0) if match else ""


def get_previous_price(item_q: str, loc_q: str, source: str):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT price_num, checked_at FROM price_logs
        WHERE item_query = ? AND location_query = ? AND source_name = ? AND price_num IS NOT NULL
        ORDER BY id DESC LIMIT 1
        """,
        (item_q.lower().strip(), loc_q.lower().strip(), source),
    )
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def save_price_log(user_id: int, item_q: str, loc_q: str, source: str, price_num, price_raw: str, link: str):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO price_logs (user_id, item_query, location_query, source_name, price_num, price_raw, link, checked_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            item_q.lower().strip(),
            loc_q.lower().strip(),
            source,
            price_num,
            price_raw,
            link,
            datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    conn.close()


def search_items_anywhere(item_name: str, location_name: str = "Lagos, Nigeria"):
    if GoogleSearch is None:
        return [], (
            "SerpAPI SDK is unavailable. Install google-search-results from "
            "requirements.txt, then restart."
        )

    api_key = get_secret("SERPAPI_KEY")
    if not api_key:
        return [], "SERPAPI_KEY is not configured."

    clean_item = (item_name or "").strip()
    clean_loc = (location_name or "").strip() or "Lagos, Nigeria"
    if not clean_item:
        return [], "Enter an item name before searching."

    results = []
    search_errors = []
    maps_params = {
        "engine": "google_maps",
        "type": "search",
        "q": f"{clean_item} in {clean_loc}" if clean_loc else clean_item,
        "hl": "en",
        "api_key": api_key,
    }
    try:
        maps_res = GoogleSearch(maps_params).get_dict()
        if "error" in maps_res:
            search_errors.append(str(maps_res["error"]))
        else:
            for result in maps_res.get("local_results", []):
                result_type = result.get("type")
                if isinstance(result_type, list):
                    result_type = ", ".join(result_type)
                price = (
                    result.get("price")
                    or _extract_price_from_text(result.get("description", ""))
                    or _extract_price_from_text(str(result.get("extensions", "")))
                    or "Check web/store for price"
                )
                details = " | ".join(
                    filter(
                        None,
                        [
                            result_type,
                            (
                                f"Rating: {result.get('rating')} "
                                f"({result.get('reviews', 0)} reviews)"
                            )
                            if result.get("rating")
                            else None,
                            result.get("phone"),
                            result.get("open_state") or result.get("hours"),
                        ],
                    )
                ) or result.get("description", "No extra details")
                results.append(
                    {
                        "Title": result.get("title", "N/A"),
                        "Price": price,
                        "Address": result.get("address") or clean_loc or "Address not listed",
                        "Details": details,
                        "Source": "Google Maps",
                        "Link": result.get("website") or result.get("place_link", ""),
                    }
                )
    except Exception as exc:
        search_errors.append(f"Google Maps search failed: {exc}")

    shop_params = {
        "engine": "google_shopping",
        "q": f"{clean_item} {clean_loc}".strip(),
        "hl": "en",
        "api_key": api_key,
    }
    try:
        shop_res = GoogleSearch(shop_params).get_dict()
        if "error" in shop_res:
            search_errors.append(str(shop_res["error"]))
        else:
            for result in shop_res.get("shopping_results", []):
                details = " | ".join(
                    filter(
                        None,
                        [
                            f"Rating: {result.get('rating')}" if result.get("rating") else None,
                            result.get("delivery"),
                            result.get("snippet"),
                        ],
                    )
                ) or "Shopping listing"
                results.append(
                    {
                        "Title": result.get("title", "N/A"),
                        "Price": (
                            result.get("price")
                            or result.get("extracted_price")
                            or "See link for price"
                        ),
                        "Address": result.get("source", "Online seller"),
                        "Details": details,
                        "Source": "Google Shopping",
                        "Link": result.get("link") or result.get("product_link", ""),
                    }
                )
    except Exception as exc:
        search_errors.append(f"Google Shopping search failed: {exc}")

    missing_price_values = {
        "",
        "check web/store for price",
        "see link for price",
    }
    if not results or any(
        str(result["Price"]).strip().lower() in missing_price_values
        for result in results
    ):
        web_params = {
            "engine": "google",
            "q": f"{clean_item} price address {clean_loc}".strip(),
            "hl": "en",
            "api_key": api_key,
        }
        try:
            web_res = GoogleSearch(web_params).get_dict()
            if "error" in web_res:
                search_errors.append(str(web_res["error"]))
            else:
                for result in web_res.get("organic_results", []):
                    snippet = result.get("snippet", "")
                    rich_snippet = result.get("rich_snippet") or {}
                    rich_top = rich_snippet.get("top") or {}
                    rich = rich_top.get("detected_extensions") or {}
                    price = (
                        rich.get("price")
                        or _extract_price_from_text(snippet)
                        or "See link for price"
                    )
                    results.append(
                        {
                            "Title": result.get("title", "N/A"),
                            "Price": str(price),
                            "Address": clean_loc or "Web result",
                            "Details": snippet or "No extra details",
                            "Source": "Google Web",
                            "Link": result.get("link", ""),
                        }
                    )
        except Exception as exc:
            search_errors.append(f"Google Web search failed: {exc}")

    if results:
        return results, None
    return [], "; ".join(search_errors) or None


# ==========================================
# 2. INITIALIZE & RESTORE PERSISTENT LOGIN
# ==========================================
init_db()

query_token = st.query_params.get("session", "")
current_user = st.session_state.get("current_user")

if not current_user and query_token:
    restored_user = get_user_by_token(query_token)
    if restored_user:
        st.session_state["current_user"] = restored_user
        st.session_state["session_token"] = query_token
        current_user = restored_user

if not current_user:
    st.title("Welcome — Sign In Once to Continue")
    st.caption("Your session stays active across visits until you click Sign Out, and your work is saved automatically.")

    auth_tab1, auth_tab2 = st.tabs(["Sign In", "Create Account"])

    with auth_tab1:
        with st.form("login_form"):
            login_email = st.text_input("Email")
            login_password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign In", type="primary")
            if submitted:
                user = authenticate_user(login_email, login_password)
                if user:
                    token = create_session(user["id"])
                    st.session_state["current_user"] = user
                    st.session_state["session_token"] = token
                    st.query_params["session"] = token
                    st.rerun()
                else:
                    st.error("Invalid email or password.")

    with auth_tab2:
        with st.form("register_form"):
            reg_name = st.text_input("Your Name")
            reg_email = st.text_input("Email")
            reg_password = st.text_input("Create Password", type="password")
            reg_submit = st.form_submit_button("Create Account", type="primary")
            if reg_submit:
                if not reg_email or not reg_password:
                    st.warning("Please enter both email and password.")
                else:
                    ok, msg = create_user(reg_email, reg_name, reg_password)
                    if ok:
                        user = authenticate_user(reg_email, reg_password)
                        token = create_session(user["id"])
                        st.session_state["current_user"] = user
                        st.session_state["session_token"] = token
                        st.query_params["session"] = token
                        st.rerun()
                    else:
                        st.error(msg)
    st.stop()


# ==========================================
# 3. LOAD USER WORKSPACE SO THEY MEET THEIR WORK
# ==========================================
user_id = current_user["id"]
if "workspace_loaded" not in st.session_state:
    ws = load_workspace(user_id)
    st.session_state["ws_item"] = ws["draft_item"]
    st.session_state["ws_location"] = ws["draft_location"]
    st.session_state["ws_notes"] = ws["draft_notes"]
    st.session_state["workspace_loaded"] = True

with st.sidebar:
    st.markdown(f"**Signed in as:** {current_user['display_name']}")
    st.caption(current_user["email"])
    if st.button("Sign Out"):
        delete_session(st.session_state.get("session_token", ""))
        st.session_state.clear()
        st.query_params.clear()
        st.rerun()

st.title("Price Tracker & AI Decision Hub")

tab_price, tab_ai = st.tabs(["Price & Price-Drop Finder", "Spending & Decision AI"])

# ==========================================
# 4. TAB 1: LIVE PRICE, LOCATION & PRICE-CHANGE ALERTS
# ==========================================
with tab_price:
    st.subheader("Search Item Prices, Sellers & Price Movements")

    col1, col2 = st.columns(2)
    with col1:
        item_q = st.text_input(
            "Item to search",
            value=st.session_state.get("ws_item", ""),
            placeholder="e.g., Wireless headphones or 50kg rice",
        )
    with col2:
        loc_q = st.text_input(
            "Location (City, Area, State, or Country)",
            value=st.session_state.get("ws_location", ""),
            placeholder="e.g., Ikeja, Lagos, Nigeria",
        )

    draft_notes = st.text_area(
        "My Saved Notes / Work in Progress (auto-saved when you leave and return)",
        value=st.session_state.get("ws_notes", ""),
        height=90,
        placeholder="Jot down budget targets, store ideas, or what you are comparing...",
    )  
serpapi_key = get_secret("SERPAPI_KEY")
if not serpapi_key:
    st.info("Add SERPAPI_KEY to .env (locally) or Secrets (on Streamlit Cloud) to enable live prices.")
else:
    # Save work in progress whenever inputs change or button is clicked
    if (
        item_q != st.session_state.get("ws_item", "")
        or loc_q != st.session_state.get("ws_location", "")
        or draft_notes != st.session_state.get("ws_notes", "")
    ):
        st.session_state["ws_item"] = item_q
        st.session_state["ws_location"] = loc_q
        st.session_state["ws_notes"] = draft_notes
        save_workspace(user_id, item_q, loc_q, draft_notes, "Price & Price-Drop Finder")

    if st.button("Search Price & Check Up/Down Changes", type="primary"):
        save_workspace(user_id, item_q, loc_q, draft_notes, "Price & Price-Drop Finder")
        if not item_q.strip():
            st.warning("Enter an item name before searching.")
        else:
            with st.spinner("Searching listings, addresses, and prices..."):
                listings, error = search_items_anywhere(item_q, loc_q)

            if error:
                st.error(f"Search error: {error}")
            elif not listings:
                st.info("No listings returned for that query. Try a broader item or location name.")
            else:
                st.caption(f"Showing {len(listings)} results")
                ai_lines = []
                for item in listings:
                    title = item["Title"]
                    source = item["Source"]
                    price_raw = str(item["Price"])
                    price_num = parse_price(price_raw)
                    link = item["Link"]

                    prev = get_previous_price(item_q, loc_q, source)
                    status_text = "New price tracked (no prior check yet)"
                    if prev and price_num is not None and prev["price_num"] is not None:
                        diff = price_num - prev["price_num"]
                        if diff < 0:
                            status_text = f"PRICE WENT DOWN by {abs(diff):,.2f} (previous: {prev['price_num']:,.2f})"
                        elif diff > 0:
                            status_text = f"PRICE WENT UP by {diff:,.2f} (previous: {prev['price_num']:,.2f})"
                        else:
                            status_text = "PRICE UNCHANGED since last check"

                    save_price_log(user_id, item_q, loc_q, source, price_num, price_raw, link)
                    ai_lines.append(
                        f"{title} | Price: {price_raw} | Address: {item['Address']} | "
                        f"Details: {item['Details']} | Source: {source} | Change: {status_text}"
                    )

                    with st.container(border=True):
                        st.subheader(title)
                        st.write(f"**Price:** {price_raw}")
                        st.write(f"**Address:** {item['Address']}")
                        st.write(f"**Details:** {item['Details']} ({source})")
                        st.write(f"Price Movement: **{status_text}**")
                        if link:
                            st.link_button("View listing", link)

                st.session_state["latest_search_summary"] = "\n".join(ai_lines)

# ==========================================
# 5. TAB 2: AI FOR SPENDING PATTERNS, COMPARISON & DECISIONS
# ==========================================
with tab_ai:
    st.subheader("AI Advisor: Spending Patterns, Price Comparisons & Decisions")

    default_context = st.session_state.get(
        "latest_search_summary",
        "No recent search run yet. Paste your spending figures or run a search in Tab 1 first.",
    )
    context_input = st.text_area(
        "Spending & Price Data for the AI (include verified totals, categories, or search results)",
        value=f"{default_context}\n\nSaved User Notes:\n{st.session_state.get('ws_notes', '')}".strip(),
        height=150,
    )
    user_goal = st.text_input(
        "What do you want the AI to explain, compare, or help you decide?",
        placeholder="e.g., Compare these prices, explain spending trade-offs, and tell me the best choice.",
    )

    if st.button("Run AI Analysis", type="primary"):
        if not user_goal.strip():
            st.warning("Please enter what you want the AI to analyze or decide.")
        elif genai is None:
            st.error(
                "Google Gen AI SDK is unavailable. Ensure google-genai is installed "
                "from requirements.txt, then redeploy."
            )
        elif "GEMINI_API_KEY" not in st.secrets:
            st.error("Missing GEMINI_API_KEY in Streamlit secrets.")
        else:
            client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
            prompt = f"""
You are a helpful, clear decision and spending assistant.
Rely strictly on the provided data below. Do not invent prices, discounts, or guarantees not in the data.
1. Explain spending patterns or trade-offs if spending numbers are present.
2. Compare the listed options, sellers, or price movements clearly.
3. Give a practical recommendation to help the user decide.

DATA:
{context_input}

REQUEST:
{user_goal}
"""
            with st.spinner("Analyzing data and preparing recommendation..."):
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                )
            st.markdown(response.text)
