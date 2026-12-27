"""Real-data ETL for UCI #222 Bank Marketing (41,188 rows, 2008-2010, CC BY 4.0).

Zero synthetic rows! Returns 3 aligned matrices:
- X_crm   (19 strictly pre-call, non-macro CRM/demographic features)
- X_macro (24 features adding 5 non-stationary macro series)
- X_leak  (25 features adding post-call `duration`)
"""

from __future__ import annotations

import csv
import io
import math
import sqlite3
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from bank_regime_ai.config import (
    AGE_BANDS,
    CRM_FEATURE_NAMES,
    LEAKED_FEATURE_NAMES,
    MACRO_FEATURE_NAMES,
    MONTHS,
    RAW_CSV_REL,
    UCI_ZIP_URL,
    WITH_MACRO_FEATURES,
)


def _age_band(age: int) -> str:
    if age < 30:
        return "<30"
    if age < 45:
        return "30-44"
    if age < 60:
        return "45-59"
    return "60+"


def ensure_raw_csv(root: Path, url: str = UCI_ZIP_URL) -> Path:
    dest = root / RAW_CSV_REL
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = urllib.request.urlopen(url, timeout=45).read()
    with zipfile.ZipFile(io.BytesIO(data)) as z1:
        with zipfile.ZipFile(io.BytesIO(z1.read("bank-additional.zip"))) as z2:
            raw = z2.read("bank-additional/bank-additional-full.csv")
    dest.write_bytes(raw)
    return dest


def export_offline_slice(raw_csv: Path, slice_csv: Path, n_per_year: int = 60) -> Path:
    slice_csv.parent.mkdir(parents=True, exist_ok=True)
    with raw_csv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter=";")
        fieldnames = list(reader.fieldnames or [])
        by_year: dict[int, list[dict[str, str]]] = {2008: [], 2009: [], 2010: []}
        prev_m = -1
        yr = 2008
        for row in reader:
            m = MONTHS.index(row["month"])
            if prev_m >= 0 and m < prev_m:
                yr += 1
            prev_m = m
            by_year.setdefault(yr, []).append(row)

    chosen: list[dict[str, str]] = []
    for yv in (2008, 2009, 2010):
        rows = by_year.get(yv, [])
        if not rows:
            continue
        step = max(1, len(rows) // n_per_year)
        chosen.extend(rows[::step][:n_per_year])

    with slice_csv.open("w", newline="", encoding="utf-8") as out:
        w = csv.DictWriter(out, fieldnames=fieldnames, delimiter=";")
        w.writeheader()
        w.writerows(chosen)
    return slice_csv


def build_warehouse(csv_path: Path, warehouse_path: Path) -> dict[str, Any]:
    with csv_path.open("r", encoding="utf-8") as fh:
        raw_rows = list(csv.DictReader(fh, delimiter=";"))

    total_raw = len(raw_rows)
    seen: set[tuple[str, ...]] = set()
    quarantine_rows: list[tuple[Any, ...]] = []
    silver_rows: list[tuple[Any, ...]] = []
    gold_meta: list[tuple[Any, ...]] = []

    X_crm_list: list[list[float]] = []
    X_mac_list: list[list[float]] = []
    X_leak_list: list[list[float]] = []
    y_list: list[int] = []
    years_list: list[int] = []
    age_bands_list: list[str] = []
    channels_list: list[str] = []
    lead_ids: list[str] = []
    row_seqs: list[int] = []

    prev_m = -1
    yr = 2008
    pdays_999_count = 0
    dur_zero_count = 0
    unknown_total_cells = 0

    for raw_idx, r in enumerate(raw_rows, start=1):
        m_idx = MONTHS.index(r["month"])
        if prev_m >= 0 and m_idx < prev_m:
            yr += 1
        prev_m = m_idx

        key = tuple(r.values())
        if key in seen:
            quarantine_rows.append((f"RAW-{raw_idx:05d}", yr, r["month"], "EXACT_DUPLICATE"))
            continue
        seen.add(key)

        age = int(r["age"])
        dur = float(r["duration"])
        camp = float(r["campaign"])
        pdays_raw = int(r["pdays"])
        prev = float(r["previous"])
        emp = float(r["emp.var.rate"])
        cpi = float(r["cons.price.idx"])
        cci = float(r["cons.conf.idx"])
        eur = float(r["euribor3m"])
        nremp = float(r["nr.employed"])
        y = 1 if r["y"].strip().lower() == "yes" else 0

        if pdays_raw == 999:
            pdays_999_count += 1
            is_prev = 0.0
            pdays_clean = 30.0
        else:
            is_prev = 1.0
            pdays_clean = float(pdays_raw)

        if dur == 0.0:
            dur_zero_count += 1

        unk_cnt = sum(1 for v in r.values() if v.strip().lower() == "unknown")
        unknown_total_cells += unk_cnt
        is_cell = 1.0 if r["contact"].strip().lower() == "cellular" else 0.0
        pout = r["poutcome"].strip().lower()
        pout_suc = 1.0 if pout == "success" else 0.0
        pout_fail = 1.0 if pout == "failure" else 0.0
        job = r["job"].strip().lower()
        j_ret = 1.0 if job == "retired" else 0.0
        j_stu = 1.0 if job == "student" else 0.0
        j_bc = 1.0 if job == "blue-collar" else 0.0
        j_adm = 1.0 if job in ("admin.", "management") else 0.0
        ed_uni = 1.0 if r["education"].strip().lower() == "university.degree" else 0.0
        m_sin = 1.0 if r["marital"].strip().lower() == "single" else 0.0
        has_hous = 1.0 if r["housing"].strip().lower() == "yes" else 0.0
        has_loan = 1.0 if r["loan"].strip().lower() == "yes" else 0.0
        def_unk = 1.0 if r["default"].strip().lower() == "unknown" else 0.0
        ang = 2.0 * math.pi * (m_idx / 12.0)
        msin, mcos = math.sin(ang), math.cos(ang)

        crm_feats = [
            float(age), is_prev, pdays_clean, camp, prev,
            is_cell, pout_suc, pout_fail,
            j_ret, j_stu, j_bc, j_adm,
            ed_uni, m_sin, has_hous, has_loan, def_unk,
            msin, mcos,
        ]
        mac_feats = [emp, cpi, cci, eur, nremp]

        ab = _age_band(age)
        ch = r["contact"].strip().lower()
        lid = f"BANK-{len(lead_ids) + 1:05d}"

        X_crm_list.append(crm_feats)
        X_mac_list.append(crm_feats + mac_feats)
        X_leak_list.append(crm_feats + mac_feats + [dur])
        y_list.append(y)
        years_list.append(yr)
        age_bands_list.append(ab)
        channels_list.append(ch)
        lead_ids.append(lid)
        row_seqs.append(len(lead_ids))

        silver_rows.append((
            lid, raw_idx, yr, r["month"], ab, ch, age, int(is_prev),
            int(pdays_clean), int(dur), int(dur == 0), unk_cnt, round(eur, 3), y,
        ))

    years_arr = np.asarray(years_list, dtype=np.int32)
    idx_0809 = np.where(years_arr <= 2009)[0]
    idx_2010 = np.where(years_arr >= 2010)[0]

    n0809 = len(idx_0809)
    c_tr = int(n0809 * 0.65)
    c_ca = int(n0809 * 0.80)
    n2010 = len(idx_2010)
    c_sc = int(n2010 * 0.30)

    splits = np.empty(len(y_list), dtype=object)
    splits[idx_0809[:c_tr]] = "train"
    splits[idx_0809[c_tr:c_ca]] = "cal"
    splits[idx_0809[c_ca:]] = "test"
    if n2010 > 0:
        splits[idx_2010[:c_sc]] = "shift_cal"
        splits[idx_2010[c_sc:]] = "shift_test"

    for i in range(len(y_list)):
        gold_meta.append((
            lead_ids[i], row_seqs[i], int(years_arr[i]), str(splits[i]),
            age_bands_list[i], channels_list[i], int(y_list[i]),
        ))

    if warehouse_path.exists():
        warehouse_path.unlink()
    warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(warehouse_path))
    cur = con.cursor()
    cur.executescript(
        """
        CREATE TABLE bronze_quarantine (
            raw_ref TEXT PRIMARY KEY,
            campaign_year INTEGER,
            month TEXT,
            reason TEXT
        );
        CREATE TABLE silver_campaigns (
            lead_id TEXT PRIMARY KEY,
            raw_idx INTEGER,
            campaign_year INTEGER,
            month TEXT,
            age_band TEXT,
            channel TEXT,
            age INTEGER,
            is_prev_contacted INTEGER,
            pdays_clean INTEGER,
            duration_sec INTEGER,
            is_duration_zero INTEGER,
            unknown_fields_count INTEGER,
            euribor3m REAL,
            y INTEGER
        );
        CREATE TABLE gold_features (
            lead_id TEXT PRIMARY KEY,
            row_seq INTEGER,
            campaign_year INTEGER,
            split TEXT,
            age_band TEXT,
            channel TEXT,
            y INTEGER
        );
        """
    )
    cur.executemany("INSERT INTO bronze_quarantine VALUES (?,?,?,?)", quarantine_rows)
    cur.executemany("INSERT INTO silver_campaigns VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", silver_rows)
    cur.executemany("INSERT INTO gold_features VALUES (?,?,?,?,?,?,?)", gold_meta)
    con.commit()

    quar_n = cur.execute("SELECT COUNT(*) FROM bronze_quarantine").fetchone()[0]
    sil_n = cur.execute("SELECT COUNT(*) FROM silver_campaigns").fetchone()[0]
    yrs_n = cur.execute("SELECT COUNT(DISTINCT campaign_year) FROM silver_campaigns").fetchone()[0]
    ab_n = cur.execute("SELECT COUNT(DISTINCT age_band) FROM silver_campaigns").fetchone()[0]
    max_tr = cur.execute("SELECT MAX(row_seq) FROM gold_features WHERE split='train'").fetchone()[0] or 0
    min_ca = cur.execute("SELECT MIN(row_seq) FROM gold_features WHERE split='cal'").fetchone()[0] or 0
    max_ca = cur.execute("SELECT MAX(row_seq) FROM gold_features WHERE split='cal'").fetchone()[0] or 0
    min_te = cur.execute("SELECT MIN(row_seq) FROM gold_features WHERE split='test'").fetchone()[0] or 0
    max_te = cur.execute("SELECT MAX(row_seq) FROM gold_features WHERE split='test'").fetchone()[0] or 0
    min_sh = cur.execute("SELECT MIN(row_seq) FROM gold_features WHERE split LIKE 'shift_%'").fetchone()[0] or (max_te + 1)
    nulls_n = cur.execute("SELECT COUNT(*) FROM silver_campaigns WHERE euribor3m IS NULL OR y IS NULL").fetchone()[0]
    con.close()

    is_full = total_raw > 1000
    assertions = [
        {"name": "raw_rows_accounted", "value": int(sil_n + quar_n), "passed": (sil_n + quar_n) == total_raw},
        {"name": "exact_duplicates_quarantined", "value": int(quar_n), "passed": (quar_n == 12 if is_full else quar_n >= 0)},
        {"name": "silver_dedup_rows", "value": int(sil_n), "passed": (sil_n == 41176 if is_full else sil_n >= 100)},
        {"name": "pdays_999_sentinel_repaired", "value": int(pdays_999_count), "passed": (pdays_999_count > 39000 if is_full else pdays_999_count >= 10)},
        {"name": "zero_leakage_train_cal_test_2010", "value": 0 if (max_tr < min_ca and max_ca < min_te and max_te < min_sh) else 1, "passed": (max_tr < min_ca and max_ca < min_te and max_te < min_sh)},
        {"name": "three_campaign_years_2008_2010", "value": int(yrs_n), "passed": yrs_n == 3},
        {"name": "four_age_bands", "value": int(ab_n), "passed": ab_n == 4},
        {"name": "zero_null_engineered_fields", "value": int(nulls_n), "passed": nulls_n == 0},
    ]

    X_crm = np.asarray(X_crm_list, dtype=np.float64)
    X_macro = np.asarray(X_mac_list, dtype=np.float64)
    X_leak = np.asarray(X_leak_list, dtype=np.float64)
    y_arr = np.asarray(y_list, dtype=np.int32)
    ab_arr = np.asarray(age_bands_list)
    ch_arr = np.asarray(channels_list)

    eur_col = WITH_MACRO_FEATURES.index("euribor3m")
    year_stats = []
    for yv in sorted(set(years_list)):
        m = years_arr == yv
        ev = X_macro[m, eur_col]
        year_stats.append({
            "year": int(yv),
            "rows": int(np.sum(m)),
            "subscribed": int(np.sum(y_arr[m])),
            "sub_rate_pct": round(float(np.mean(y_arr[m]) * 100.0), 2),
            "euribor_min": round(float(ev.min()), 3),
            "euribor_max": round(float(ev.max()), 3),
        })

    split_stats = {
        sp: {"rows": int(np.sum(splits == sp)), "subscribed": int(np.sum(y_arr[splits == sp])), "sub_rate_pct": round(float(np.mean(y_arr[splits == sp]) * 100.0), 2)}
        for sp in ("train", "cal", "test", "shift_cal", "shift_test")
        if np.any(splits == sp)
    }

    return {
        "X_crm": X_crm,
        "X_macro": X_macro,
        "X_leak": X_leak,
        "y": y_arr,
        "years": years_arr,
        "splits": splits,
        "age_bands": ab_arr,
        "channels": ch_arr,
        "lead_ids": lead_ids,
        "row_seqs": np.asarray(row_seqs, dtype=np.int32),
        "sql_assertions": assertions,
        "summary": {
            "source": "UCI ML Repository #222 — Bank Marketing (bank-additional-full.csv, Moro et al. 2014, CC BY 4.0).",
            "synthetic_rows": 0,
            "raw_rows": int(total_raw),
            "quarantined_duplicates": int(quar_n),
            "silver_clean_rows": int(sil_n),
            "pdays_999_sentinel_rows": int(pdays_999_count),
            "duration_zero_rows": int(dur_zero_count),
            "unknown_cells_total": int(unknown_total_cells),
            "subscribed_total": int(np.sum(y_arr)),
            "subscribed_pct": round(float(np.mean(y_arr) * 100.0), 2),
            "feature_names": list(CRM_FEATURE_NAMES),
            "macro_feature_names": list(MACRO_FEATURE_NAMES),
            "with_macro_feature_names": list(WITH_MACRO_FEATURES),
            "leaked_feature_names": list(LEAKED_FEATURE_NAMES),
            "age_bands": list(AGE_BANDS),
            "year_breakdown": year_stats,
            "splits": split_stats,
        },
    }
