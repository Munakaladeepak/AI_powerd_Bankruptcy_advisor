import re

import pandas as pd
import streamlit as st
from scoring import calculate_risk
from dashboard import (
    create_risk_gauge,
    get_shap_dataframe,
    create_shap_bar_chart,
    create_radar_chart,
    generate_advisory,
)
from pdf_export import generate_pdf

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI-Powered Bankruptcy Risk Advisor",
    page_icon="⚖️",
    layout="centered",
)

TOTAL_STEPS = 5
STEP_LABELS = {
    1: "Company Information",
    2: "Financial Position",
    3: "Operational Metrics",
    4: "Debt & Ratios",
    5: "Risk Assessment",
}

INDUSTRY_OPTIONS = [
    "Retail",
    "Manufacturing",
    "Services",
    "Technology",
    "Construction",
    "Food & Beverage",
    "Healthcare",
    "Other",
]

# ── Session-state initialisation ─────────────────────────────────────────────
def init_session_state():
    if "current_step" not in st.session_state:
        st.session_state.current_step = 1

    if "wizard_data" not in st.session_state:
        st.session_state.wizard_data = {
            # Step 1 – Company Information
            "company_name": "",
            "industry": "",
            "company_age": None,
            "employee_count": None,
            # Step 2 – Financial Position
            "total_assets": None,
            "total_liabilities": None,
            "current_assets": None,
            "current_liabilities": None,
            "net_worth": None,
            "retained_earnings": None,
            "cash_equivalents": None,
            # Step 3 – Operational Metrics
            "annual_revenue": None,
            "net_income": None,
            "operating_cash_flow": None,
            "inventory_value": None,
            "accounts_receivable": None,
            # Step 4 – Debt & Ratios
            "interest_bearing_debt": None,
            "annual_interest_expense": None,
        }

    if "risk_result" not in st.session_state:
        st.session_state.risk_result = None


# ── Shared UI helpers ─────────────────────────────────────────────────────────
def render_header():
    st.title("⚖️ AI-Powered Bankruptcy Risk Advisor")
    st.caption("Answer a few questions about your company to receive an AI-driven risk assessment.")
    st.divider()


def render_progress():
    step = st.session_state.current_step
    label = STEP_LABELS.get(step, "")
    # On the results page (step 5) show "Results" label but keep bar full
    display_step = min(step, TOTAL_STEPS)
    st.markdown(f"**Step {display_step} of {TOTAL_STEPS} — {label}**")
    st.progress(display_step / TOTAL_STEPS)
    st.write("")  # small spacer


# ── Step renderers ────────────────────────────────────────────────────────────
def render_step_1():
    st.subheader("🏢 Company Information")
    st.markdown("Tell us a bit about the company you'd like to assess.")
    st.write("")

    with st.form("step_1_form"):
        company_name = st.text_input(
            "Company Name",
            value=st.session_state.wizard_data["company_name"] or "",
            placeholder="e.g. Acme Corporation",
        )

        industry = st.selectbox(
            "Industry",
            options=INDUSTRY_OPTIONS,
            index=(
                INDUSTRY_OPTIONS.index(st.session_state.wizard_data["industry"])
                if st.session_state.wizard_data["industry"] in INDUSTRY_OPTIONS
                else 0
            ),
        )

        company_age = st.number_input(
            "Company Age (years)",
            min_value=0,
            step=1,
            value=int(st.session_state.wizard_data["company_age"])
            if st.session_state.wizard_data["company_age"] is not None
            else 0,
            help="How many years has the company been operating?",
        )

        employee_count = st.number_input(
            "Number of Employees",
            min_value=1,
            step=1,
            value=int(st.session_state.wizard_data["employee_count"])
            if st.session_state.wizard_data["employee_count"] is not None
            else 1,
            help="Total full-time equivalent headcount.",
        )

        submitted = st.form_submit_button("Next →", use_container_width=True, type="primary")

    if submitted:
        # Validation
        if not company_name.strip():
            st.error("⚠️ Company name cannot be empty. Please enter a valid name.")
            return
        if employee_count < 1:
            st.error("⚠️ Employee count must be at least 1.")
            return

        # Persist to session state and advance
        st.session_state.wizard_data.update({
            "company_name": company_name.strip(),
            "industry": industry,
            "company_age": company_age,
            "employee_count": employee_count,
        })
        st.session_state.current_step = 2
        st.rerun()


def render_step_2():
    st.subheader("📊 Financial Position")
    st.markdown("Enter the latest figures from your balance sheet. Use your most recent annual or quarterly report.")
    st.write("")

    d = st.session_state.wizard_data  # shorthand

    def _float(key):
        """Return stored float or 0.0 for pre-filling."""
        return float(d[key]) if d[key] is not None else 0.0

    with st.form("step_2_form"):
        total_assets = st.number_input(
            "Total Assets ($)",
            min_value=0.0,
            step=1000.0,
            value=_float("total_assets"),
            format="%.2f",
            help="Everything your business owns — cash, equipment, inventory, property.",
        )
        total_liabilities = st.number_input(
            "Total Liabilities ($)",
            min_value=0.0,
            step=1000.0,
            value=_float("total_liabilities"),
            format="%.2f",
            help="Everything your business owes — loans, unpaid bills, debts.",
        )
        current_assets = st.number_input(
            "Current Assets ($)",
            min_value=0.0,
            step=1000.0,
            value=_float("current_assets"),
            format="%.2f",
            help="Assets you can convert to cash within 12 months.",
        )
        current_liabilities = st.number_input(
            "Current Liabilities ($)",
            min_value=0.0,
            step=1000.0,
            value=_float("current_liabilities"),
            format="%.2f",
            help="Debts due within the next 12 months.",
        )
        net_worth = st.number_input(
            "Net Worth / Equity ($)",
            step=1000.0,
            value=_float("net_worth"),
            format="%.2f",
            help="Total Assets minus Total Liabilities. Can be negative if insolvent.",
        )
        retained_earnings = st.number_input(
            "Retained Earnings ($)",
            step=1000.0,
            value=_float("retained_earnings"),
            format="%.2f",
            help="Accumulated profit kept in the business over time. Can be negative if cumulative losses.",
        )
        cash_equivalents = st.number_input(
            "Cash & Cash Equivalents ($)",
            min_value=0.0,
            step=1000.0,
            value=_float("cash_equivalents"),
            format="%.2f",
            help="Cash on hand plus money in bank accounts.",
        )

        col1, col2 = st.columns(2)
        with col1:
            back = st.form_submit_button("← Back", use_container_width=True)
        with col2:
            submitted = st.form_submit_button("Next →", use_container_width=True, type="primary")

    if back:
        st.session_state.current_step = 1
        st.rerun()

    if submitted:
        # Validation — non-negative assets and liabilities
        errors = []
        fields = {
            "Total Assets": total_assets,
            "Total Liabilities": total_liabilities,
            "Current Assets": current_assets,
            "Current Liabilities": current_liabilities,
            "Cash & Cash Equivalents": cash_equivalents,
        }
        for name, val in fields.items():
            if val is None or val < 0:
                errors.append(name)

        if errors:
            st.error(f"⚠️ The following fields must be 0 or greater: {', '.join(errors)}")
            return

        # Soft warning: technically insolvent
        if total_assets < total_liabilities:
            st.warning(
                "⚠️ Total Assets are less than Total Liabilities — "
                "this indicates technical insolvency. You may still proceed."
            )

        # Persist and advance
        st.session_state.wizard_data.update({
            "total_assets": total_assets,
            "total_liabilities": total_liabilities,
            "current_assets": current_assets,
            "current_liabilities": current_liabilities,
            "net_worth": net_worth,
            "retained_earnings": retained_earnings,
            "cash_equivalents": cash_equivalents,
        })
        st.session_state.current_step = 3
        st.rerun()


def render_step_3():
    st.subheader("⚙️ Operational Metrics")
    st.markdown("Provide figures from your income statement and cash-flow statement for the last 12 months.")
    st.write("")

    d = st.session_state.wizard_data

    def _float(key, default=0.0):
        return float(d[key]) if d[key] is not None else default

    with st.form("step_3_form"):
        annual_revenue = st.number_input(
            "Annual Revenue ($)",
            min_value=0.0,
            step=1000.0,
            value=_float("annual_revenue"),
            format="%.2f",
            help="Total sales / income over the last 12 months.",
        )
        net_income = st.number_input(
            "Net Income ($)",
            step=1000.0,
            value=_float("net_income"),
            format="%.2f",
            help="Profit or loss after all expenses. Can be negative if the company is losing money.",
        )
        operating_cash_flow = st.number_input(
            "Operating Cash Flow ($)",
            step=1000.0,
            value=_float("operating_cash_flow"),
            format="%.2f",
            help="Cash generated from normal business operations. Can be negative.",
        )
        inventory_value = st.number_input(
            "Inventory Value ($)",
            min_value=0.0,
            step=1000.0,
            value=_float("inventory_value"),
            format="%.2f",
            help="Current value of unsold goods / stock. Enter 0 if not applicable.",
        )
        accounts_receivable = st.number_input(
            "Accounts Receivable ($)",
            min_value=0.0,
            step=1000.0,
            value=_float("accounts_receivable"),
            format="%.2f",
            help="Money owed to you by customers. Enter 0 if none.",
        )

        col1, col2 = st.columns(2)
        with col1:
            back = st.form_submit_button("← Back", use_container_width=True)
        with col2:
            submitted = st.form_submit_button("Next →", use_container_width=True, type="primary")

    if back:
        st.session_state.current_step = 2
        st.rerun()

    if submitted:
        # Annual Revenue must be > 0; others just require a value (can be 0 or negative)
        if annual_revenue <= 0:
            st.error("⚠️ Annual Revenue must be greater than $0.")
            return

        # Inventory and Accounts Receivable must be >= 0 (enforced by min_value, belt-and-suspenders)
        errors = []
        for name, val in {
            "Inventory Value": inventory_value,
            "Accounts Receivable": accounts_receivable,
        }.items():
            if val is None or val < 0:
                errors.append(name)

        if errors:
            st.error(f"⚠️ The following fields must be 0 or greater: {', '.join(errors)}")
            return

        # Persist and advance
        st.session_state.wizard_data.update({
            "annual_revenue": annual_revenue,
            "net_income": net_income,
            "operating_cash_flow": operating_cash_flow,
            "inventory_value": inventory_value,
            "accounts_receivable": accounts_receivable,
        })
        st.session_state.current_step = 4
        st.rerun()


def render_step_4():
    st.subheader("💳 Debt & Ratios")
    st.markdown("Enter figures related to your interest-bearing obligations.")
    st.write("")

    d = st.session_state.wizard_data

    def _float(key):
        return float(d[key]) if d[key] is not None else 0.0

    with st.form("step_4_form"):
        interest_bearing_debt = st.number_input(
            "Total Interest-Bearing Debt ($)",
            min_value=0.0,
            step=1000.0,
            value=_float("interest_bearing_debt"),
            format="%.2f",
            help="Total debt that accrues interest — loans, credit lines, bonds.",
        )
        annual_interest_expense = st.number_input(
            "Annual Interest Expense ($)",
            min_value=0.0,
            step=1000.0,
            value=_float("annual_interest_expense"),
            format="%.2f",
            help="Total interest paid over the last 12 months.",
        )

        col1, col2 = st.columns(2)
        with col1:
            back = st.form_submit_button("← Back", use_container_width=True)
        with col2:
            analyze = st.form_submit_button(
                "Analyze My Risk →", use_container_width=True, type="primary"
            )

    if back:
        st.session_state.current_step = 3
        st.rerun()

    if analyze:
        # Validation
        errors = []
        for name, val in {
            "Total Interest-Bearing Debt": interest_bearing_debt,
            "Annual Interest Expense": annual_interest_expense,
        }.items():
            if val is None or val < 0:
                errors.append(name)

        if errors:
            st.error(f"⚠️ The following fields must be 0 or greater: {', '.join(errors)}")
            return

        # Persist debt fields
        st.session_state.wizard_data.update({
            "interest_bearing_debt": interest_bearing_debt,
            "annual_interest_expense": annual_interest_expense,
        })

        # Run scoring
        with st.spinner("Analyzing risk… this may take a moment."):
            try:
                result = calculate_risk(st.session_state.wizard_data)
                st.session_state.risk_result = result
                st.session_state.current_step = 5
                st.rerun()
            except FileNotFoundError as exc:
                st.error(
                    f"❌ Model file not found: {exc}\n\n"
                    "Make sure the `Model/` folder contains `bankruptcy_model_final.pkl`, "
                    "`feature_names_final.json`, and `model_config_final.json`."
                )
            except Exception as exc:
                st.error(f"❌ Scoring failed: {exc}")


def render_step_5():
    result = st.session_state.get("risk_result")
    if result is None:
        st.error("No risk result found. Please complete all steps first.")
        return

    # Attach wizard_data for company context if missing
    result["wizard_data"] = st.session_state.wizard_data

    company_name = st.session_state.wizard_data.get("company_name", "Company")
    industry = st.session_state.wizard_data.get("industry", "Business")

    st.subheader(f"📋 Risk Assessment Results: {company_name}")
    st.caption(f"Industry: {industry} | Evaluated using 12 Key Financial Metrics")

    # 1. RISK GAUGE (Top, prominent)
    gauge_fig = create_risk_gauge(result["probability"], result["risk_category"])
    st.plotly_chart(gauge_fig, use_container_width=True)

    # ── PDF Export button ────────────────────────────────────────────────────
    shap_df_for_pdf = get_shap_dataframe(result["feature_vector"], result["computed_features"])
    advisory_md_for_pdf = generate_advisory(result, shap_df_for_pdf)

    safe_name = re.sub(r"[^\w\-]", "_", company_name)
    pdf_filename = f"{safe_name}_risk_assessment.pdf"

    with st.spinner("Preparing PDF…"):
        pdf_bytes = generate_pdf(
            wizard_data=st.session_state.wizard_data,
            risk_result=result,
            advisory_text=advisory_md_for_pdf,
        )

    st.download_button(
        label="\U0001f4c4 Export PDF Report",
        data=pdf_bytes,
        file_name=pdf_filename,
        mime="application/pdf",
        use_container_width=False,
        type="primary",
    )

    st.write("")

    # Pre-compute SHAP dataframe
    shap_df = get_shap_dataframe(result["feature_vector"], result["computed_features"])

    # 2. TABS: Visual Charts, Advisory Report, Data Table
    tab_charts, tab_advisory, tab_details = st.tabs([
        "📊 Risk Drivers & Health Overview",
        "📝 Executive Advisory Report",
        "🔍 Feature Ratio Details",
    ])

    with tab_charts:
        col1, col2 = st.columns([1, 1])

        with col1:
            shap_fig = create_shap_bar_chart(shap_df)
            st.plotly_chart(shap_fig, use_container_width=True)

        with col2:
            radar_fig = create_radar_chart(result["computed_features"])
            st.plotly_chart(radar_fig, use_container_width=True)

    with tab_advisory:
        advisory_md = generate_advisory(result, shap_df)
        st.markdown(advisory_md)

    with tab_details:
        st.markdown("#### 12 Core Computed Financial Ratios")
        df_display = pd.DataFrame([
            {"Feature Metric": k, "Computed Raw Value": v}
            for k, v in result["computed_features"].items()
        ])
        st.dataframe(df_display, use_container_width=True, hide_index=True)

    with st.expander("🔍 Debug: Session State Wizard Data"):
        st.json(st.session_state.wizard_data)

    st.divider()
    if st.button("← Start Over", use_container_width=True, type="secondary"):
        st.session_state.current_step = 1
        st.session_state.risk_result = None
        # Reset wizard_data to blank
        for key in st.session_state.wizard_data:
            st.session_state.wizard_data[key] = None
        st.session_state.wizard_data["company_name"] = ""
        st.session_state.wizard_data["industry"] = ""
        st.rerun()


# ── Router ────────────────────────────────────────────────────────────────────
STEP_RENDERERS = {
    1: render_step_1,
    2: render_step_2,
    3: render_step_3,
    4: render_step_4,
    5: render_step_5,
}


def main():
    init_session_state()
    render_header()
    render_progress()

    renderer = STEP_RENDERERS.get(st.session_state.current_step)
    if renderer:
        renderer()
    else:
        st.error("Unknown step. Please refresh the page.")


if __name__ == "__main__":
    main()
