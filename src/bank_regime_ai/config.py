"""Configuration constants for bank-marketing-regime-conformal-platform."""

from __future__ import annotations

PLATFORM_NAME = "bank-marketing-regime-conformal-platform"
VERSION = "1.0.0"
AUTHOR = "Alejandro Montejo de Luna"
SEED = 20261227

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
RAW_CSV_REL = "data/raw/bank-additional-full.csv"
SLICE_CSV_REL = "examples/sample_uci222_slice.csv"

MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
AGE_BANDS = ("<30", "30-44", "45-59", "60+")
CHANNELS = ("cellular", "telephone")

# 19 strictly pre-call, non-macro CRM/demographic features (no year-proxy macro series, no post-call duration!)
CRM_FEATURE_NAMES = [
    "age",
    "is_prev_contacted",
    "pdays_clean",
    "campaign",
    "previous",
    "is_cellular",
    "poutcome_success",
    "poutcome_failure",
    "job_retired",
    "job_student",
    "job_blue_collar",
    "job_admin_mgmt",
    "edu_university",
    "marital_single",
    "has_housing_loan",
    "has_personal_loan",
    "default_unknown",
    "month_sin",
    "month_cos",
]
FEATURE_NAMES = list(CRM_FEATURE_NAMES)

MACRO_FEATURE_NAMES = [
    "emp_var_rate",
    "cons_price_idx",
    "cons_conf_idx",
    "euribor3m",
    "nr_employed",
]

WITH_MACRO_FEATURES = CRM_FEATURE_NAMES + MACRO_FEATURE_NAMES       # 24 features
LEAKED_FEATURE_NAMES = WITH_MACRO_FEATURES + ["duration"]            # 25 features

# Illustrative outbound banking call-center unit economics (100% illustrative teaching tariffs)
CALL_COST_EUR = 38.0          # Loaded outbound banking agent + compliance cost
DEPOSIT_LTV_EUR = 180.0       # Illustrative net margin / LTV per term deposit
HITL_REVIEW_COST_EUR = 6.0    # Supervisor callback triage cost
BAYES_THRESHOLD = CALL_COST_EUR / DEPOSIT_LTV_EUR  # 0.2111
CONFORMAL_ALPHA = 0.10        # 90% split conformal target

RESULTS_DIR = "results"
ASSETS_DIR = "assets"
DOCS_DIR = "docs"
WAREHOUSE_FILENAME = "bank_warehouse.sqlite"
LEDGER_FILENAME = "audit_ledger.sqlite"
METRICS_FILENAME = "metrics.json"
SERVING_MODEL_FILENAME = "serving_model.json"
DOSSIER_FILENAME = "bank_marketing_governance_dossier.md"
