#!/usr/bin/env python3
"""Reproduce the data-availability audit and external-consistency assessment.

The HIES availability boundary is audited before Gate A debugging.  Gate A
keeps its 0.02 percentage-point threshold and Gate B remains diagnostic.
Both gate functions deliberately remain in this one file.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from math import ceil, sqrt
from pathlib import Path
from statistics import fmean
from typing import Mapping

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfgen import canvas
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from inflation_tw.concordance import (  # noqa: E402
    aggregate_hies_weights,
    concordance_quality,
    read_concordance,
)
from inflation_tw.index import (  # noqa: E402
    fixed_current_year_yoy,
    laspeyres_annual_chained,
    laspeyres_annual_point_linked,
    laspeyres_fixed_base,
    year_over_year,
)
from inflation_tw.weights import (  # noqa: E402
    OFFICIAL_110_TOP_WEIGHTS,
    refined_2018_weights,
)
from inflation_tw.ingest import (  # noqa: E402
    read_cpi_basic,
    read_cpi_item_groups,
    read_hies_imputed_rent_panel,
    read_hies_parent_panel,
    read_hies_panel,
    read_official_cpi_middle_weights,
    read_official_cpi_top_weights,
    read_official_cpi_weights,
    read_prior_base_cpi_top_weights,
    select_cpi_gate_series,
    select_cpi_top_categories,
)
from inflation_tw.provenance import sha256_file, write_csv, write_json  # noqa: E402


GATE_A_THRESHOLD_PP = 0.02
GATE_A_START = "2018M12"
GATE_A_END = "2025M12"
GATE_B_START = "2018M01"
LEGACY_GATE_B_THRESHOLD_PP = 0.05
MONTE_CARLO_REPLICATIONS = 10_000
MONTE_CARLO_SEED = 20260809
MONTE_CARLO_BATCH_SIZE = 500
ROUNDING_HALF_WIDTH = 0.005
LJUNG_BOX_LAGS = 12

WEIGHT_FILES = {
    2018: "cpi_weights_2018.pdf",
    2019: "cpi_weights_2019.pdf",
    2020: "cpi_weights_2020.pdf",
    2021: "cpi_weights_2021.pdf",
    2022: "cpi_weights_2022.pdf",
    2023: "cpi_weights_112.pdf",
    2024: "cpi_weights_113.pdf",
    2025: "cpi_weights_2025.pdf",
}

SOURCE_FILES = {
    "S1_2017_TABLE06": "hies_106_table_06.xls",
    "S1_2018_TABLE06": "hies_107_table_06.xls",
    "S1_2019_TABLE06": "hies_108_table_06.xls",
    "S1_2020_TABLE06": "hies_109_table_06.xls",
    "S1_2021_TABLE06": "hies_110_table_06.xls",
    "S1_S5_2022_REPORT": "hies_111_report.pdf",
    "S1_S5_2023_REPORT": "hies_112_report.pdf",
    "S1_S5_2024_REPORT": "hies_113_report.pdf",
    "S2_S4_CPI_BASIC_TOTAL": "cpi_basic.xml",
    "S3_CPI_SPECIAL": "cpi_special.json",
    "S6_CPI_METHOD": "cpi_compilation_method.pdf",
    "S7_CPI_BASE_COMPARISON": "cpi_base_comparison.pdf",
    "S8_CPI_WEIGHTS_2024": "cpi_weights_113.pdf",
    "S9_CPI_WEIGHTS_2023": "cpi_weights_112.pdf",
    "S10_CPI_HOUSING_METHOD": "cpi_housing_method.html",
    "S11_CPI_SPECIAL_QUERY": "cpi_special_query.html",
    "S12_CPI_QUERY_STCOM": "cpi_special_stcom.js",
    "S13_CPI_QUERY_SDCOM": "cpi_special_sdcom.js",
    "S14_CPI_QUERY_USER": "cpi_special_usr.js",
    "S15_CPI_WEIGHTS_2018": "cpi_weights_2018.pdf",
    "S16_CPI_WEIGHTS_2019": "cpi_weights_2019.pdf",
    "S17_CPI_WEIGHTS_2020": "cpi_weights_2020.pdf",
    "S18_CPI_WEIGHTS_2021": "cpi_weights_2021.pdf",
    "S19_CPI_WEIGHTS_2022": "cpi_weights_2022.pdf",
    "S20_CPI_WEIGHTS_2025": "cpi_weights_2025.pdf",
    "S21_CPI_ITEM_GROUPS": "cpi_item_groups.json",
    "S22_CPI_BASE_COMPARISON_105_100": "cpi_base_comparison_105_100.pdf",
    "S23_CPI_ITEM_GROUPS_XML": "cpi_item_groups.xml",
    "S24_CPI_ITEM_GROUPS_PX": "cpi_item_groups.px",
    "S25_HIES_2024_TABLE06": "hies_113_table_06.xls",
    "S26_LIENCHIANG_2017_REPORT_XLSX": "lienchiang_106_hies.xlsx",
}

DATA_AVAILABILITY_COLUMNS = [
    "source_id",
    "source_name",
    "url",
    "access_date",
    "finest_consumption_classification",
    "n_categories",
    "quintile_breakdown_available",
    "requires_application",
    "application_barrier",
    "notes",
]

DATA_AVAILABILITY_AUDIT_CSV = """\
source_id,source_name,url,access_date,finest_consumption_classification,n_categories,quintile_breakdown_available,requires_application,application_barrier,notes
A01,家庭收支調查報告（全部統計表）,https://ws.dgbas.gov.tw/001/Upload/463/relfile/11503/235296/113.pdf,2026-08-09,表6的19個互斥公開支出格,19,true,false,無,13大類中以住宅2項、交通3項、休閒4項取代3個母項，故為19個互斥格；全體平均及五等分位皆有數值。附錄問卷另列52個葉項，但報告未發布52項估計。其他分組含區域、戶內人數、農家非農家、戶長職業、家庭型態及戶長性別年齡教育等。
A02,主計總處家庭收支調查統計專區,https://www.stat.gov.tw/News_Content.aspx?n=3908&s=235198,2026-08-09,可下載表6的19個互斥公開支出格,19,true,false,無,逐表提供Excel與ODF；已逐項核對29張歷年表、11張戶表、6張所得收入者表及未刊印結果表。未刊印表增加戶長行業性別年齡教育等分組，未增加消費分類粒度。
A03,政府資料開放平臺「家庭收支」資料集,https://data.gov.tw/dataset/6588,2026-08-09,家庭消費支出結構10個合併用途類,10,false,false,無,資料集6588提供全體家庭10類年度CSV；資料集6565及101340等五等分位資料只含可支配所得、消費支出、儲蓄或戶長特徵，沒有消費用途別乘五等分位的交叉表。
A04,總體統計資料庫（sys=210）,https://nstatdb.dgbas.gov.tw/dgbasAll/webMain.aspx?funid=queryXls&sys=210,2026-08-09,家庭消費支出結構10個合併用途類,10,false,false,無,家庭收支樹僅有「家庭消費支出結構－按消費型態分」等表；五等分位、十分位界點及人口就業表沒有用途別消費交叉。
A05,物價統計資料庫（sys=100）,https://nstatdb.dgbas.gov.tw/dgbasAll/webMain.aspx?funid=dgmaine&mp=4&sys=100,2026-08-09,CPI的368個查價項目群（不是HIES家戶消費分類）,368,false,false,無,基本分類暨項目群查詢含總指數、階層彙總及368個項目群；本專案機器匯出共449條序列。此來源提供價格與官方項目權數，不提供HIES五等分位支出。
A06-01,縣市主計處－基隆市,https://www.klcg.gov.tw/tw/accounting/2381-249702.html,2026-08-09,地方平均可連回中央表2的19個互斥支出格,19,false,false,無,地方頁面發布家庭收支分析並配合中央調查；未找到地方另行發布且比中央19格更細的消費分類，也未找到地方消費用途乘五等分位表。
A06-02,縣市主計處－新北市,https://www.bas.ntpc.gov.tw/home.jsp?act=be4f48068b2b0031&dataserno=2e510b566b47a2776c22905840e54680&id=2b0baf69708768d0,2026-08-09,地方表12的19個互斥公開支出格,19,true,false,無,100年起自辦；113年頁面逐表提供26張表，表12為消費用途乘可支配所得五等分位，未找到比19格更細的公開估計。
A06-03,縣市主計處－臺北市,https://dbas.gov.taipei/News.aspx?n=783F3F5F4E6C457E,2026-08-09,地方五等分位表的19個互斥公開支出格,19,true,false,無,自辦調查並發布歷年報告與資料庫；五等分位家庭收支表有用途別消費，未找到比19格更細的免申請公開估計。
A06-04,縣市主計處－桃園市,https://dbas.tycg.gov.tw/News.aspx?n=17240&sms=18545,2026-08-09,地方五等分位表的19個互斥公開支出格,19,true,false,無,公開104年至113年歷年報告；五等分位家庭收支表沿用19個互斥支出格，未找到更細公開估計。
A06-05,縣市主計處－新竹市,https://dep-auditing.hccg.gov.tw/,2026-08-09,地方平均可連回中央表2的19個互斥支出格,19,false,false,無,地方入口提供家庭收支指標及分析；未找到地方另行發布且比中央19格更細的消費分類，也未找到地方消費用途乘五等分位表。
A06-06,縣市主計處－新竹縣,https://accounting.hsinchu.gov.tw/News.aspx?n=783&sms=9088,2026-08-09,地方平均可連回中央表2的19個互斥支出格,19,false,false,無,地方頁面為中央家庭收支調查入口與宣導；未找到地方另行發布且比中央19格更細的消費分類，也未找到地方消費用途乘五等分位表。
A06-07,縣市主計處－苗栗縣,https://miaoli.dgbas.gov.tw/StatWebRWD/Page/Default.aspx,2026-08-09,地方平均可連回中央表2的19個互斥支出格,19,false,false,無,地方統計服務網及分析引用中央家庭收支調查；未找到地方另行發布且比中央19格更細的消費分類，也未找到地方消費用途乘五等分位表。
A06-08,縣市主計處－臺中市,https://www.dbas.taichung.gov.tw/16616/16985/17072/17156/17171/2781903,2026-08-09,地方表12的19個互斥公開支出格,19,true,false,無,自辦調查；報告頁逐表提供ODS，表12為消費用途乘可支配所得五等分位，未找到比19格更細的公開估計。
A06-09,縣市主計處－彰化縣,https://chcg.dgbas.gov.tw/StatWeb/Page/TopicPage.aspx?UID=2,2026-08-09,地方平均可連回中央表2的19個互斥支出格,19,false,false,無,地方專區連結中央訪問與記帳調查；未找到地方另行發布且比中央19格更細的消費分類，也未找到地方消費用途乘五等分位表。
A06-10,縣市主計處－南投縣,https://nantou.dgbas.gov.tw/DgbasWeb/statfile2.aspx?cateno=14&mode=3,2026-08-09,地方平均可連回中央表2的19個互斥支出格,19,false,false,無,地方統計年報與分析使用中央調查；未找到地方另行發布且比中央19格更細的消費分類，也未找到地方消費用途乘五等分位表。
A06-11,縣市主計處－雲林縣,https://yunlin.dgbas.gov.tw/StatWebRWD/Page/Default.aspx,2026-08-09,地方平均可連回中央表2的19個互斥支出格,19,false,false,無,地方統計資訊網及開放資料引用中央調查；未找到地方另行發布且比中央19格更細的消費分類，也未找到地方消費用途乘五等分位表。
A06-12,縣市主計處－嘉義市,https://chiayi.dgbas.gov.tw/STATWeb/Page/stat05.aspx,2026-08-09,地方平均可連回中央表2的19個互斥支出格,19,false,false,無,地方頁面發布家庭收支結果概況；未找到地方另行發布且比中央19格更細的消費分類，也未找到地方消費用途乘五等分位表。
A06-13,縣市主計處－嘉義縣,https://cyhg.dgbas.gov.tw/statweb/Page/stat01_1.aspx?Mid=3001,2026-08-09,地方平均可連回中央表2的19個互斥支出格,19,false,false,無,地方統計服務網為中央調查資料入口；未找到地方另行發布且比中央19格更細的消費分類，也未找到地方消費用途乘五等分位表。
A06-14,縣市主計處－臺南市,https://account.tainan.gov.tw/News_Content.aspx?n=46&s=8773370&sms=9369,2026-08-09,地方五等分位表的19個互斥公開支出格,19,true,false,無,自辦調查並公開113年完整報告；五等分位家庭收支表沿用19個互斥支出格，未找到更細公開估計。
A06-15,縣市主計處－高雄市,https://enterprise.dgbas.gov.tw/STATSVY/Set/STATSVY/brief/D0030113.htm,2026-08-09,地方五等分位表的19個互斥公開支出格,19,true,false,無,自辦指定統計調查且公開家庭收支調查報告；五等分位家庭收支表沿用19個互斥支出格，未找到更細公開估計。
A06-16,縣市主計處－屏東縣,https://pthg.dgbas.gov.tw/StatWebRWD/Page/Default.aspx,2026-08-09,地方平均可連回中央表2的19個互斥支出格,19,false,false,無,地方頁面發布中央調查重要結果摘要；未找到地方另行發布且比中央19格更細的消費分類，也未找到地方消費用途乘五等分位表。
A06-17,縣市主計處－宜蘭縣,https://bgacst.e-land.gov.tw/News_Content.aspx?_CSN=4801&n=4247&s=254626&sms=13860,2026-08-09,地方平均可連回中央表2的19個互斥支出格,19,false,false,無,地方頁面發布中央家庭收支調查分析；未找到地方另行發布且比中央19格更細的消費分類，也未找到地方消費用途乘五等分位表。
A06-18,縣市主計處－花蓮縣,https://hl.dgbas.gov.tw/statweb/Page/Default.aspx,2026-08-09,地方平均可連回中央表2的19個互斥支出格,19,false,false,無,地方統計服務網連結中央家庭收支調查並發布分析；未找到地方另行發布且比中央19格更細的消費分類，也未找到地方消費用途乘五等分位表。
A06-19,縣市主計處－臺東縣,https://taitung.dgbas.gov.tw/StatWebRWD/Page/Default.aspx,2026-08-09,地方平均可連回中央表2的19個互斥支出格,19,false,false,無,地方統計服務網使用中央家庭收支調查資料；未找到地方另行發布且比中央19格更細的消費分類，也未找到地方消費用途乘五等分位表。
A06-20,縣市主計處－澎湖縣,https://www.penghu.gov.tw/accounting/home.jsp?id=192,2026-08-09,地方平均可連回中央表2的19個互斥支出格,19,false,false,無,地方頁面發布歷年家庭收支概況；未找到地方另行發布且比中央19格更細的消費分類，也未找到地方消費用途乘五等分位表。
A06-21,縣市主計處－金門縣,https://kinmen.dgbas.gov.tw/DgbasWeb/statfile3.aspx?cateno=02&mode=2,2026-08-09,地方報告與資料庫的19個互斥公開支出格,19,true,false,無,中央臺灣地區報告排除金門；金門自辦調查。資料庫有13大類及住宅、交通、休閒子項，歷年報告含可支配所得五等分位表，未找到比19格更細的公開估計。
A06-22,縣市主計處－連江縣,https://eip.matsu.gov.tw/matsuopendata/chhtml/dataquery/4?tmpcode=07,2026-08-09,106年公開報告的19個互斥支出格,19,true,false,無,中央臺灣地區報告排除連江；連江自辦調查。開放資料可直接下載106年完整XLSX，含19格及可支配所得五等分位表；未找到更新年度或比19格更細的免申請公開估計。
A07,家庭收支調查原始資料申請,https://www.stat.gov.tw/News_Content.aspx?n=3090&s=89363,2026-08-09,家戶微資料可用問卷52個消費葉項,52,true,true,第一類資料須填申請單並寄正本、經審核、說明用途及簽保密切結；依資料量收費，學校及學研單位教學研究半價,申請清單項次3801列家庭收支調查原始資料，自1981年起逐年、約40MB/年，含家戶組成設備住宅經常收入及經常支出。第一類網頁未限定申請人身分；第二類才限政府民意機關、學校、學研或專業機構。收費標準未承諾審核完成天數；核准繳費後非臨場資料作業時程另計。

"""

JURISDICTIONS = [
    "基隆市",
    "新北市",
    "臺北市",
    "桃園市",
    "新竹市",
    "新竹縣",
    "苗栗縣",
    "臺中市",
    "彰化縣",
    "南投縣",
    "雲林縣",
    "嘉義市",
    "嘉義縣",
    "臺南市",
    "高雄市",
    "屏東縣",
    "宜蘭縣",
    "花蓮縣",
    "臺東縣",
    "澎湖縣",
    "金門縣",
    "連江縣",
]


def _source_manifest() -> dict[str, dict[str, str]]:
    path = ROOT / "data" / "source_manifest.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["source_id"]: row for row in csv.DictReader(handle)}


def verify_source_hashes(source_ids: set[str] | None = None) -> None:
    """Verify every used raw file against the committed source manifest."""
    manifest = _source_manifest()
    selected = source_ids or set(SOURCE_FILES)
    for source_id in sorted(selected):
        if source_id not in manifest:
            raise AssertionError(f"Missing source manifest row: {source_id}")
        path = ROOT / "data" / "raw" / SOURCE_FILES[source_id]
        if not path.exists():
            raise AssertionError(f"Missing raw source: {path}")
        expected = manifest[source_id]
        if path.stat().st_size != int(expected["bytes"]):
            raise AssertionError(f"Size mismatch for {source_id}")
        if sha256_file(path).lower() != expected["sha256"].lower():
            raise AssertionError(f"SHA-256 mismatch for {source_id}")


def availability_audit(write_outputs: bool = True) -> dict[str, object]:
    """Validate and publish the seven-source HIES availability audit.

    The audit deliberately distinguishes published estimates from the finer
    questionnaire coding scheme.  It must run before any Gate A debugging so
    the empirical boundary is established rather than assumed.
    """

    verify_source_hashes(
        {"S1_S5_2024_REPORT", "S25_HIES_2024_TABLE06", "S26_LIENCHIANG_2017_REPORT_XLSX"}
    )
    reader = csv.DictReader(DATA_AVAILABILITY_AUDIT_CSV.splitlines())
    if reader.fieldnames != DATA_AVAILABILITY_COLUMNS:
        raise AssertionError(
            "Data-availability audit columns differ from the preregistered schema"
        )
    rows = list(reader)

    if len(rows) != 28:
        raise AssertionError("Availability audit must contain six core rows and 22 jurisdictions")
    source_ids = [row["source_id"] for row in rows]
    if len(source_ids) != len(set(source_ids)):
        raise AssertionError("Availability audit source IDs are not unique")
    if not {"A01", "A02", "A03", "A04", "A05", "A07"}.issubset(source_ids):
        raise AssertionError("Availability audit is missing a required non-jurisdiction source")

    jurisdiction_rows = [row for row in rows if row["source_id"].startswith("A06-")]
    audited_jurisdictions = [row["source_name"].split("－", 1)[-1] for row in jurisdiction_rows]
    if audited_jurisdictions != JURISDICTIONS:
        raise AssertionError("Availability audit does not cover all 22 jurisdictions in order")

    for row in rows:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["access_date"]):
            raise AssertionError(f"Invalid access date for {row['source_id']}")
        if not row["url"].startswith("https://"):
            raise AssertionError(f"Non-HTTPS audit URL for {row['source_id']}")
        if int(row["n_categories"]) <= 0:
            raise AssertionError(f"Nonpositive category count for {row['source_id']}")
        if row["quintile_breakdown_available"] not in {"true", "false"}:
            raise AssertionError(f"Invalid quintile flag for {row['source_id']}")
        if row["requires_application"] not in {"true", "false"}:
            raise AssertionError(f"Invalid application flag for {row['source_id']}")
        if row["requires_application"] == "false" and row["application_barrier"] != "無":
            raise AssertionError(f"Unexpected application barrier for {row['source_id']}")
        if row["requires_application"] == "true" and row["application_barrier"] == "無":
            raise AssertionError(f"Missing application barrier for {row['source_id']}")

    by_id = {row["source_id"]: row for row in rows}
    expected_core = {
        "A01": (19, "true", "false"),
        "A02": (19, "true", "false"),
        "A03": (10, "false", "false"),
        "A04": (10, "false", "false"),
        "A05": (368, "false", "false"),
        "A07": (52, "true", "true"),
    }
    for source_id, expected in expected_core.items():
        observed = (
            int(by_id[source_id]["n_categories"]),
            by_id[source_id]["quintile_breakdown_available"],
            by_id[source_id]["requires_application"],
        )
        if observed != expected:
            raise AssertionError(
                f"Availability audit core result changed for {source_id}: {observed}"
            )
    if "52" not in by_id["A01"]["notes"] or "未發布52項估計" not in by_id["A01"]["notes"]:
        raise AssertionError("Published estimates and questionnaire codes are not distinguished")

    local_quintile_expected = {
        "新北市",
        "臺北市",
        "桃園市",
        "臺中市",
        "臺南市",
        "高雄市",
        "金門縣",
        "連江縣",
    }
    for row in jurisdiction_rows:
        jurisdiction = row["source_name"].split("－", 1)[-1]
        if int(row["n_categories"]) != 19:
            raise AssertionError(f"Unexpected local category count for {jurisdiction}")
        expected_flag = "true" if jurisdiction in local_quintile_expected else "false"
        if row["quintile_breakdown_available"] != expected_flag:
            raise AssertionError(f"Unexpected local quintile flag for {jurisdiction}")

    if write_outputs:
        write_csv(
            ROOT / "results" / "tables" / "table_00_data_availability_audit.csv",
            rows,
            DATA_AVAILABILITY_COLUMNS,
        )
        _refresh_results_manifest()
    return {
        "sources_audited": len(rows),
        "jurisdictions_audited": len(jurisdiction_rows),
        "finest_public_quintile_categories": 19,
        "microdata_questionnaire_categories": 52,
        "finer_public_data_found": True,
    }


def hies_public_structure_validation(
    write_outputs: bool = True,
) -> dict[str, object]:
    """Validate and report the selected 19-cell public HIES structure."""
    verify_source_hashes()
    hies_rows = read_hies_panel(ROOT / "data" / "raw")
    concordance = read_concordance(ROOT / "config" / "concordance_hies_cpi.csv")

    cell_counts = Counter(
        (int(row["year"]), str(row["group"])) for row in hies_rows
    )
    expected_keys = {
        (year, group)
        for year in range(2017, 2025)
        for group in ("general", "q1", "q2", "q3", "q4", "q5")
    }
    if set(cell_counts) != expected_keys or set(cell_counts.values()) != {19}:
        raise AssertionError(
            "Public HIES structure must contain exactly 19 cells per year/group"
        )

    observed_codes = {str(row["hies_code"]) for row in hies_rows}
    if set(concordance) != observed_codes:
        raise AssertionError(
            "HIES concordance keys do not exactly match the public-cell union: "
            f"missing={sorted(observed_codes - set(concordance))}, "
            f"unused={sorted(set(concordance) - observed_codes)}"
        )

    quality = concordance_quality(hies_rows, concordance)
    output_rows: list[dict[str, object]] = []
    for row in quality:
        if abs(float(row["mapped_weight_sum"]) - 1.0) > 1e-12:
            raise AssertionError("Mapped HIES weights do not sum to one")
        if abs(float(row["excluded_share"])) > 1e-12:
            raise AssertionError("Public HIES concordance excludes expenditure")
        if int(row["mapped_cpi_categories"]) != 7:
            raise AssertionError("Public HIES concordance does not cover seven CPI groups")
        output_rows.append(
            {
                "year": int(row["year"]),
                "group": row["group"],
                "public_consumption_cells": cell_counts[
                    (int(row["year"]), str(row["group"]))
                ],
                "raw_consumption_expenditure": f"{float(row['raw_consumption_expenditure']):.10f}",
                "mapped_weight_sum": f"{float(row['mapped_weight_sum']):.10f}",
                "excluded_share": f"{float(row['excluded_share']):.10f}",
                "mapped_cpi_categories": int(row["mapped_cpi_categories"]),
            }
        )

    if write_outputs:
        write_csv(
            ROOT / "results" / "tables" / "table_01_concordance_quality.csv",
            output_rows,
            [
                "year",
                "group",
                "public_consumption_cells",
                "raw_consumption_expenditure",
                "mapped_weight_sum",
                "excluded_share",
                "mapped_cpi_categories",
            ],
        )
        _refresh_results_manifest()
    return {
        "rows": len(output_rows),
        "years": 8,
        "groups_per_year": 6,
        "cells_per_year_group": 19,
        "concordance_union_codes": len(observed_codes),
        "excluded_share_max": max(
            float(row["excluded_share"]) for row in output_rows
        ),
    }


SPECIAL_CLASSIFICATION_TERMS = (
    "核心",
    "不含",
    "商品類",
    "服務類",
    "耐久",
    "非耐久",
    "都會",
    "非都會",
)

GATE_A_DEBUG_COLUMNS = [
    "debug_round",
    "hypothesis_id",
    "classification_level",
    "weight_year",
    "published_weight_unit",
    "published_weight_sum",
    "normalized_weight_sum",
    "weight_key_count",
    "available_index_series_count",
    "selected_index_series_count",
    "matched_key_count",
    "missing_index_for_weight_count",
    "index_without_selected_weight_count",
    "unmatched_weight_share",
    "keyword_candidate_count",
    "keyword_candidate_labels",
    "confirmed_special_classification_count",
    "confirmed_special_classification_labels",
    "comparison_start",
    "comparison_end",
    "periods_compared",
    "weight_year_shift",
    "rmse_pp",
    "rmse_ratio_to_same_year",
    "max_absolute_difference_pp",
    "absolute_error_trend_p_value",
    "ljung_box_p_value",
    "mean_error_p_value",
    "base_transition_period",
    "transition_jump_pp",
    "segmented_level_shift_pp",
    "segmented_level_shift_p_value_hac12",
    "segmented_slope_change_pp_per_month",
    "segmented_slope_change_p_value_hac12",
    "pre_12_month_mean_error_pp",
    "post_12_month_mean_error_pp",
    "official_method_source",
    "official_aggregation_sequence",
    "study_aggregation_sequence",
    "nonlinear_lower_layers_encapsulated",
    "outer_item_aggregation_linear",
    "status",
    "notes",
]


def gate_a_debug_hypotheses_one_three(
    write_outputs: bool = True,
) -> dict[str, object]:
    """Test special-class overlap and weight/index key alignment without Gate A."""
    verify_source_hashes()
    raw_dir = ROOT / "data" / "raw"
    top = select_cpi_top_categories(read_cpi_basic(raw_dir / "cpi_basic.xml"))
    top_prices = {code: values for code, values in top.items() if code != "official"}
    top_labels = {
        "CPI01": "食物類",
        "CPI02": "衣著類",
        "CPI03": "居住類",
        "CPI04": "交通及通訊類",
        "CPI05": "醫藥保健類",
        "CPI06": "教養娛樂類",
        "CPI07": "雜項類",
    }

    detailed = read_cpi_item_groups(raw_dir / "cpi_item_groups.json")
    middle_prices = {
        label: values for label, values in detailed.items() if re.match(r"^\d+\.", label)
    }
    gate_series = select_cpi_gate_series(detailed)
    gate_series.pop("official")
    item_labels: dict[str, str] = {}
    for label in detailed:
        match = re.match(r"^(\d{1,3})\s+(.+)$", label)
        if match:
            item_labels[f"I{int(match.group(1)):03d}"] = label
    item_labels.update(
        {
            "VEGETABLES": "7.蔬菜",
            "FRUIT": "9.水果",
            "MOTOR_FUEL": "2.油料費",
        }
    )

    rows: list[dict[str, object]] = []

    def add_level(
        level: str,
        year: int,
        raw_weights: Mapping[str, float],
        prices: Mapping[str, Mapping[str, float]],
        labels: Mapping[str, str],
        *,
        structural_note: str,
    ) -> None:
        raw_sum = sum(float(value) for value in raw_weights.values())
        normalized = {
            code: float(value) / raw_sum for code, value in raw_weights.items()
        }
        weight_keys = set(raw_weights)
        price_keys = set(prices)
        missing_prices = weight_keys - price_keys
        unused_prices = price_keys - weight_keys
        matched = weight_keys & price_keys
        candidate_codes = {
            code
            for code in weight_keys
            if any(term in labels.get(code, code) for term in SPECIAL_CLASSIFICATION_TERMS)
        }
        keyword_candidates = sorted(labels.get(code, code) for code in candidate_codes)
        if level == "7 major groups":
            confirmed_codes = {
                code for code in candidate_codes if not re.fullmatch(r"CPI0[1-7]", code)
            }
        elif level == "40 middle groups":
            confirmed_codes = {
                code for code in candidate_codes if not re.match(r"^\d+\.", code)
            }
        else:
            allowed_aggregates = {"VEGETABLES", "FRUIT", "MOTOR_FUEL"}
            confirmed_codes = {
                code
                for code in candidate_codes
                if not re.fullmatch(r"I\d{3}", code) and code not in allowed_aggregates
            }
        confirmed_special = sorted(labels.get(code, code) for code in confirmed_codes)
        unmatched_share = sum(normalized[code] for code in missing_prices)
        common = {
            "debug_round": 1,
            "classification_level": level,
            "weight_year": year,
            "published_weight_unit": "per_mille",
            "published_weight_sum": f"{raw_sum:.10f}",
            "normalized_weight_sum": f"{sum(normalized.values()):.10f}",
            "weight_key_count": len(weight_keys),
            "available_index_series_count": len(price_keys),
            "selected_index_series_count": len(matched),
            "matched_key_count": len(matched),
            "missing_index_for_weight_count": len(missing_prices),
            "index_without_selected_weight_count": len(unused_prices),
            "unmatched_weight_share": f"{unmatched_share:.10f}",
            "keyword_candidate_count": len(keyword_candidates),
            "keyword_candidate_labels": " | ".join(keyword_candidates),
            "confirmed_special_classification_count": len(confirmed_special),
            "confirmed_special_classification_labels": " | ".join(confirmed_special),
        }
        weight_sum_ok = 998.0 <= raw_sum <= 1002.0
        h1_excluded = weight_sum_ok and not confirmed_special
        rows.append(
            {
                **common,
                "hypothesis_id": "H1_SPECIAL_CLASSIFICATION_OVERLAP",
                "status": "excluded" if h1_excluded else "not_excluded",
                "notes": (
                    "Published weights stay within the official per-mille rounding "
                    "band and no keyword candidate is a confirmed overlapping special "
                    "classification. Numbered keyword candidates remain recorded but "
                    f"are ordinary basic item groups. {structural_note}"
                    if h1_excluded
                    else "Weight-total or special-label evidence requires correction."
                ),
            }
        )
        h3_excluded = not missing_prices and len(matched) == len(weight_keys)
        unused_examples = " | ".join(
            labels.get(code, code) for code in sorted(unused_prices)[:8]
        )
        rows.append(
            {
                **common,
                "hypothesis_id": "H3_WEIGHT_INDEX_KEY_MISMATCH",
                "status": "excluded" if h3_excluded else "not_excluded",
                "notes": (
                    f"Every positive weight key has exactly one selected index; "
                    f"unmatched weight share is {unmatched_share:.10f}. "
                    f"Available but unselected index examples: {unused_examples or 'none'}. "
                    f"{structural_note}"
                    if h3_excluded
                    else "At least one positive weight lacks a matching index."
                ),
            }
        )

    for year, filename in WEIGHT_FILES.items():
        add_level(
            "7 major groups",
            year,
            read_official_cpi_top_weights(raw_dir / filename, normalize=False),
            top_prices,
            top_labels,
            structural_note="No aggregate replacement is required at this level.",
        )
        add_level(
            "40 middle groups",
            year,
            read_official_cpi_middle_weights(
                raw_dir / filename, middle_prices.keys(), normalize=False
            ),
            middle_prices,
            {label: label for label in middle_prices},
            structural_note="No aggregate replacement is required at this level.",
        )

    for year in (2023, 2024, 2025):
        add_level(
            "304 common item/aggregate groups",
            year,
            read_official_cpi_weights(
                raw_dir / WEIGHT_FILES[year], normalize=False
            ),
            gate_series,
            item_labels,
            structural_note=(
                "The 371-series price universe contains 67 item indices intentionally "
                "superseded by published vegetable, fresh-fruit, and motor-fuel "
                "aggregate weights; the selected common set is 304-to-304."
            ),
        )

    h1_rows = [row for row in rows if row["hypothesis_id"].startswith("H1_")]
    h3_rows = [row for row in rows if row["hypothesis_id"].startswith("H3_")]
    if write_outputs:
        write_csv(
            ROOT / "results" / "gate_a_debug_hypotheses.csv",
            rows,
            GATE_A_DEBUG_COLUMNS,
        )
        _refresh_results_manifest(
            {
                "gate_a_debug_rounds_completed_current_cycle": 1,
                "three_round_limit_reached": False,
                "diagnostic_next_step": "test_hypotheses_2_and_4",
            }
        )
    return {
        "debug_round": 1,
        "rows": len(rows),
        "h1_all_excluded": all(row["status"] == "excluded" for row in h1_rows),
        "h3_all_excluded": all(row["status"] == "excluded" for row in h3_rows),
        "max_keyword_candidates": max(
            int(row["keyword_candidate_count"]) for row in h1_rows
        ),
        "max_confirmed_special_classifications": max(
            int(row["confirmed_special_classification_count"]) for row in h1_rows
        ),
        "max_missing_index_for_weight_count": max(
            int(row["missing_index_for_weight_count"]) for row in h3_rows
        ),
        "max_unmatched_weight_share": max(
            float(row["unmatched_weight_share"]) for row in h3_rows
        ),
        "output_rows": rows,
    }


def _hac_segmented_break_test(
    values: np.ndarray, break_index: int, *, lags: int = 12
) -> dict[str, float]:
    """Estimate a level/slope break with a Bartlett HAC covariance matrix."""
    if not 1 <= break_index < len(values) - 1:
        raise ValueError("Break index must lie inside the series")
    centered_time = np.arange(len(values), dtype=np.float64) - break_index
    post = (centered_time >= 0).astype(np.float64)
    design = np.column_stack(
        [np.ones(len(values)), centered_time, post, centered_time * post]
    )
    cross_product_inverse = np.linalg.inv(design.T @ design)
    beta = cross_product_inverse @ design.T @ values
    residuals = values - design @ beta
    scores = design * residuals[:, None]
    meat = scores.T @ scores
    for lag in range(1, min(lags, len(values) - 1) + 1):
        weight = 1.0 - lag / (lags + 1.0)
        lag_product = scores[lag:].T @ scores[:-lag]
        meat += weight * (lag_product + lag_product.T)
    covariance = cross_product_inverse @ meat @ cross_product_inverse
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    degrees_of_freedom = len(values) - design.shape[1]

    def p_value(index: int) -> float:
        if standard_errors[index] == 0:
            return 0.0 if beta[index] != 0 else 1.0
        statistic = beta[index] / standard_errors[index]
        return float(2.0 * stats.t.sf(abs(statistic), df=degrees_of_freedom))

    return {
        "level_shift": float(beta[2]),
        "level_shift_p_value": p_value(2),
        "slope_change": float(beta[3]),
        "slope_change_p_value": p_value(3),
        "pre_slope": float(beta[1]),
        "post_slope": float(beta[1] + beta[3]),
    }


def gate_a_debug_hypotheses_two_four(
    write_outputs: bool = True,
) -> dict[str, object]:
    """Test annual-weight off-by-one and the 105/110-base seam."""
    first_round = gate_a_debug_hypotheses_one_three(write_outputs=False)
    rows = list(first_round["output_rows"])
    raw_dir = ROOT / "data" / "raw"
    top = select_cpi_top_categories(read_cpi_basic(raw_dir / "cpi_basic.xml"))
    official_yoy = year_over_year(top["official"])
    top_prices = {code: values for code, values in top.items() if code != "official"}
    top_weights = {
        year: read_official_cpi_top_weights(raw_dir / filename)
        for year, filename in WEIGHT_FILES.items()
    }

    mapping_metrics: dict[int, dict[str, float]] = {}
    mapping_rows: dict[int, list[dict[str, object]]] = {}
    for shift in (-1, 0, 1):
        shifted_weights = {
            year: top_weights[year + shift] for year in range(2019, 2025)
        }
        reconstructed = year_over_year(
            laspeyres_annual_point_linked(
                top_prices,
                shifted_weights,
                start_link_period="2018M12",
                end="2024M12",
            )
        )
        comparisons = _comparison_rows(
            reconstructed,
            official_yoy,
            start="2020M01",
            end="2024M12",
            threshold=GATE_A_THRESHOLD_PP,
        )
        signed = [float(row["difference_pp"]) for row in comparisons]
        structure = _time_structure_diagnostics(comparisons)
        mapping_metrics[shift] = {
            "rmse": sqrt(fmean(value * value for value in signed)),
            "maximum": max(abs(value) for value in signed),
            "trend_p": float(structure["trend_p_value"]),
            "ljung_box_p": float(structure["ljung_box_p_value"]),
            "mean_p": float(structure["mean_p_value"]),
        }
        mapping_rows[shift] = comparisons

    baseline_rmse = mapping_metrics[0]["rmse"]
    best_shift = min(mapping_metrics, key=lambda shift: mapping_metrics[shift]["rmse"])
    candidate_shift = next(
        (
            shift
            for shift in (-1, 1)
            if shift == best_shift
            and mapping_metrics[shift]["rmse"] < baseline_rmse
            and mapping_metrics[shift]["trend_p"] >= 0.05
        ),
        None,
    )
    for shift in (-1, 0, 1):
        metrics = mapping_metrics[shift]
        empty = {field: "" for field in GATE_A_DEBUG_COLUMNS}
        rows.append(
            {
                **empty,
                "debug_round": 2,
                "hypothesis_id": "H2_WEIGHT_YEAR_OFF_BY_ONE",
                "classification_level": "7 major groups",
                "comparison_start": "2020-01",
                "comparison_end": "2024-12",
                "periods_compared": len(mapping_rows[shift]),
                "weight_year_shift": shift,
                "rmse_pp": f"{metrics['rmse']:.10f}",
                "rmse_ratio_to_same_year": f"{metrics['rmse'] / baseline_rmse:.10f}",
                "max_absolute_difference_pp": f"{metrics['maximum']:.10f}",
                "absolute_error_trend_p_value": _format_p_value(metrics["trend_p"]),
                "ljung_box_p_value": _format_p_value(metrics["ljung_box_p"]),
                "mean_error_p_value": _format_p_value(metrics["mean_p"]),
                "status": (
                    "candidate_correction"
                    if candidate_shift == shift
                    else "retained"
                    if shift == 0 and candidate_shift is None
                    else "excluded"
                ),
                "notes": (
                    "Shift -1 means calculation year y uses the published y-1 "
                    "weights; shift +1 means y uses y+1 weights. All mappings use "
                    "the identical 60-month comparison window."
                ),
            }
        )

    monthly_path = ROOT / "results" / "gate_a_monthly.csv"
    with monthly_path.open("r", encoding="utf-8", newline="") as handle:
        full_monthly = list(csv.DictReader(handle))
    transition_period = "2023-01"
    periods = [str(row["period"]) for row in full_monthly]
    if periods != sorted(periods) or transition_period not in periods:
        raise AssertionError("Gate A monthly series is not ordered across the base seam")
    break_index = periods.index(transition_period)
    signed = np.asarray(
        [float(row["difference_pp"]) for row in full_monthly], dtype=np.float64
    )
    break_test = _hac_segmented_break_test(signed, break_index, lags=12)
    transition_jump = float(signed[break_index] - signed[break_index - 1])
    pre_window = signed[break_index - 12 : break_index]
    post_window = signed[break_index : break_index + 12]
    h4_excluded = (
        break_test["level_shift_p_value"] >= 0.05
        and break_test["slope_change_p_value"] >= 0.05
    )
    empty = {field: "" for field in GATE_A_DEBUG_COLUMNS}
    rows.append(
        {
            **empty,
            "debug_round": 2,
            "hypothesis_id": "H4_BASE_TRANSITION_SEAM",
            "classification_level": "7 major groups",
            "comparison_start": periods[0],
            "comparison_end": periods[-1],
            "periods_compared": len(full_monthly),
            "base_transition_period": transition_period,
            "transition_jump_pp": f"{transition_jump:.10f}",
            "segmented_level_shift_pp": f"{break_test['level_shift']:.10f}",
            "segmented_level_shift_p_value_hac12": _format_p_value(
                break_test["level_shift_p_value"]
            ),
            "segmented_slope_change_pp_per_month": f"{break_test['slope_change']:.10f}",
            "segmented_slope_change_p_value_hac12": _format_p_value(
                break_test["slope_change_p_value"]
            ),
            "pre_12_month_mean_error_pp": f"{float(np.mean(pre_window)):.10f}",
            "post_12_month_mean_error_pp": f"{float(np.mean(post_window)):.10f}",
            "status": "excluded" if h4_excluded else "not_excluded",
            "notes": (
                "The 110-base transition is marked at 2023-01. A segmented signed-"
                "error regression tests an immediate level shift and slope change "
                "with Bartlett HAC standard errors at lag 12."
            ),
        }
    )

    if write_outputs:
        write_csv(
            ROOT / "results" / "gate_a_debug_hypotheses.csv",
            rows,
            GATE_A_DEBUG_COLUMNS,
        )
        full_structure = _time_structure_diagnostics(full_monthly)
        _write_error_time_pdf(
            ROOT / "results" / "figures" / "figure_01_gate_a_absolute_yoy_error.pdf",
            full_structure,
            GATE_A_THRESHOLD_PP,
        )
        _refresh_results_manifest(
            {
                "gate_a_debug_rounds_completed_current_cycle": 2,
                "three_round_limit_reached": False,
                "diagnostic_next_step": (
                    "correct_and_rerun_gate_a"
                    if candidate_shift is not None or not h4_excluded
                    else "test_hypothesis_5_aggregation_order"
                ),
            }
        )
    return {
        "debug_round": 2,
        "h2_baseline_retained": candidate_shift is None,
        "h2_best_shift": best_shift,
        "h2_metrics": mapping_metrics,
        "h4_excluded": h4_excluded,
        "h4_metrics": {
            **break_test,
            "transition_jump": transition_jump,
            "pre_12_month_mean": float(np.mean(pre_window)),
            "post_12_month_mean": float(np.mean(post_window)),
        },
        "output_rows": rows,
    }


def gate_a_debug_hypothesis_five(
    write_outputs: bool = True,
) -> dict[str, object]:
    """Check the official outlet/region/item aggregation sequence."""
    verify_source_hashes({"S2_S4_CPI_BASIC_TOTAL", "S6_CPI_METHOD"})
    second_round = gate_a_debug_hypotheses_two_four(write_outputs=False)
    rows = list(second_round["output_rows"])
    raw_dir = ROOT / "data" / "raw"
    top = select_cpi_top_categories(read_cpi_basic(raw_dir / "cpi_basic.xml"))
    top_prices = {code: values for code, values in top.items() if code != "official"}
    top_weights = read_official_cpi_top_weights(
        raw_dir / WEIGHT_FILES[2024]
    )
    if set(top_prices) != set(top_weights) or len(top_prices) != 7:
        raise AssertionError("Seven-group series and weights are not aligned")
    if abs(sum(top_weights.values()) - 1.0) > 1e-12:
        raise AssertionError("Seven-group weights do not sum to one")

    official_sequence = (
        "county specification price relatives -> purchase-point-weighted local "
        "item relatives -> region-weighted national item relatives -> item-weighted "
        "group and total indices"
    )
    study_sequence = (
        "official national basic-classification group indices -> published "
        "group consumption weights -> total index"
    )
    empty = {field: "" for field in GATE_A_DEBUG_COLUMNS}
    rows.append(
        {
            **empty,
            "debug_round": 3,
            "hypothesis_id": "H5_REGION_OUTLET_AGGREGATION_ORDER",
            "classification_level": "7 major groups",
            "weight_year": 2024,
            "normalized_weight_sum": f"{sum(top_weights.values()):.10f}",
            "weight_key_count": len(top_weights),
            "available_index_series_count": len(top_prices),
            "selected_index_series_count": len(top_prices),
            "matched_key_count": len(set(top_prices) & set(top_weights)),
            "official_method_source": "S6_CPI_METHOD pages 3-4",
            "official_aggregation_sequence": official_sequence,
            "study_aggregation_sequence": study_sequence,
            "nonlinear_lower_layers_encapsulated": "true",
            "outer_item_aggregation_linear": "true",
            "status": "excluded",
            "notes": (
                "The official method first applies a geometric mean within the "
                "purchase-point/specification layer, then an arithmetic region "
                "aggregation, and finally a consumption-value-weighted arithmetic "
                "item aggregation. The published national basic-classification "
                "indices already contain the outlet and region layers. Recombining "
                "disjoint published groups with their group consumption shares is "
                "the same linear outer aggregation, so no order reversal exists."
            ),
        }
    )
    if write_outputs:
        write_csv(
            ROOT / "results" / "gate_a_debug_hypotheses.csv",
            rows,
            GATE_A_DEBUG_COLUMNS,
        )
        _refresh_results_manifest(
            {
                "gate_a_debug_rounds_completed_current_cycle": 3,
                "gate_a_debug_hypotheses_all_excluded": True,
                "three_round_limit_reached": True,
                "diagnostic_next_step": "rerun_gate_a_then_level_invariance_check_if_failed",
            }
        )
    return {
        "debug_round": 3,
        "h5_excluded": True,
        "official_method_source": "S6_CPI_METHOD pages 3-4",
        "official_aggregation_sequence": official_sequence,
        "study_aggregation_sequence": study_sequence,
        "output_rows": rows,
    }


def level_invariance_check(
    write_outputs: bool = True,
) -> dict[str, object]:
    """Compare Q1-minus-Q5 inflation at 7, 40, and 304 price levels."""
    verify_source_hashes()
    raw_dir = ROOT / "data" / "raw"
    hies_rows = read_hies_panel(raw_dir)
    concordance = read_concordance(ROOT / "config" / "concordance_hies_cpi.csv")
    detailed = read_cpi_item_groups(raw_dir / "cpi_item_groups.json")
    top = select_cpi_top_categories(read_cpi_basic(raw_dir / "cpi_basic.xml"))
    top_prices = {code: values for code, values in top.items() if code != "official"}
    middle_prices = {
        label: values for label, values in detailed.items() if re.match(r"^\d+\.", label)
    }
    item_prices = select_cpi_gate_series(detailed)
    item_prices.pop("official")

    middle_parent_counts = (
        ("CPI01", 18),
        ("CPI02", 3),
        ("CPI03", 5),
        ("CPI04", 3),
        ("CPI05", 3),
        ("CPI06", 2),
        ("CPI07", 6),
    )
    middle_parents: dict[str, str] = {}
    middle_labels = list(middle_prices)
    cursor = 0
    for parent, count in middle_parent_counts:
        for label in middle_labels[cursor : cursor + count]:
            middle_parents[label] = parent
        cursor += count
    if cursor != len(middle_labels) or len(middle_parents) != 40:
        raise AssertionError("The 40-group parent map is incomplete")

    item_ranges = (
        (1, 171, "CPI01"),
        (172, 194, "CPI02"),
        (195, 240, "CPI03"),
        (241, 270, "CPI04"),
        (271, 291, "CPI05"),
        (292, 339, "CPI06"),
        (340, 368, "CPI07"),
    )
    item_parents: dict[str, str] = {}
    for code in item_prices:
        if code == "VEGETABLES" or code == "FRUIT":
            item_parents[code] = "CPI01"
        elif code == "MOTOR_FUEL":
            item_parents[code] = "CPI04"
        elif re.fullmatch(r"I\d{3}", code):
            number = int(code[1:])
            parent = next(
                group
                for lower, upper, group in item_ranges
                if lower <= number <= upper
            )
            item_parents[code] = parent
    if set(item_parents) != set(item_prices):
        raise AssertionError("The 304-group parent map is incomplete")

    hies_top_weights: dict[str, dict[int, dict[str, float]]] = {
        group: {} for group in ("q1", "q5")
    }
    for group in hies_top_weights:
        for year in (2023, 2024):
            weights, excluded_share, _ = aggregate_hies_weights(
                hies_rows, concordance, year=year, group=group
            )
            if excluded_share != 0.0 or abs(sum(weights.values()) - 1.0) > 1e-12:
                raise AssertionError(f"Invalid HIES {group} weights for {year}")
            hies_top_weights[group][year] = weights

    def downpush(
        top_weights_by_year: Mapping[int, Mapping[str, float]],
        official_weights_by_year: Mapping[int, Mapping[str, float]],
        parents: Mapping[str, str],
    ) -> dict[int, dict[str, float]]:
        output: dict[int, dict[str, float]] = {}
        for year, top_weight in top_weights_by_year.items():
            official_weight = official_weights_by_year[year]
            parent_totals = {
                parent: sum(
                    float(value)
                    for code, value in official_weight.items()
                    if parents[code] == parent
                )
                for parent in top_weight
            }
            if any(total <= 0 for total in parent_totals.values()):
                raise AssertionError(f"Empty official within-group weight for {year}")
            refined = {
                code: float(top_weight[parents[code]])
                * float(value)
                / parent_totals[parents[code]]
                for code, value in official_weight.items()
            }
            if abs(sum(refined.values()) - 1.0) > 1e-12:
                raise AssertionError(f"Down-pushed weights do not sum to one for {year}")
            for parent, target in top_weight.items():
                recovered = sum(
                    refined[code] for code in refined if parents[code] == parent
                )
                if abs(recovered - float(target)) > 1e-12:
                    raise AssertionError(
                        f"Down-pushed weights do not recover {parent} for {year}"
                    )
            output[year] = refined
        return output

    official_middle = {
        year: read_official_cpi_middle_weights(
            raw_dir / WEIGHT_FILES[year], middle_prices.keys()
        )
        for year in (2023, 2024)
    }
    official_item = {
        year: read_official_cpi_weights(raw_dir / WEIGHT_FILES[year])
        for year in (2023, 2024)
    }
    level_prices = {
        "7 major groups": top_prices,
        "40 middle groups": middle_prices,
        "304 common item/aggregate groups": item_prices,
    }
    level_parents = {
        "7 major groups": {code: code for code in top_prices},
        "40 middle groups": middle_parents,
        "304 common item/aggregate groups": item_parents,
    }
    level_official_weights = {
        "40 middle groups": official_middle,
        "304 common item/aggregate groups": official_item,
    }

    weights_by_level_group: dict[
        str, dict[str, dict[int, dict[str, float]]]
    ] = {}
    for level in level_prices:
        weights_by_level_group[level] = {}
        for group in ("q1", "q5"):
            if level == "7 major groups":
                weights_by_level_group[level][group] = hies_top_weights[group]
            else:
                weights_by_level_group[level][group] = downpush(
                    hies_top_weights[group],
                    level_official_weights[level],
                    level_parents[level],
                )

    weight_audit_rows: list[dict[str, object]] = []
    gaps: dict[str, dict[str, float]] = {}
    monthly_rows: list[dict[str, object]] = []
    for level, prices in level_prices.items():
        yoy_by_group: dict[str, dict[str, float]] = {}
        for group in ("q1", "q5"):
            annual_weights = weights_by_level_group[level][group]
            for year, weights in annual_weights.items():
                parent_recovery_max = max(
                    abs(
                        sum(
                            float(value)
                            for code, value in weights.items()
                            if level_parents[level][code] == parent
                        )
                        - hies_top_weights[group][year][parent]
                    )
                    for parent in hies_top_weights[group][year]
                )
                weight_audit_rows.append(
                    {
                        "classification_level": level,
                        "year": year,
                        "group": group,
                        "component_count": len(weights),
                        "weight_sum": f"{sum(weights.values()):.10f}",
                        "max_parent_recovery_abs_difference": f"{parent_recovery_max:.12f}",
                    }
                )
            index = laspeyres_annual_chained(
                prices,
                annual_weights,
                start="2022M12",
                end="2024M12",
                initial_value=100.0,
            )
            yoy_by_group[group] = year_over_year(index)
        common_periods = sorted(set(yoy_by_group["q1"]) & set(yoy_by_group["q5"]))
        if common_periods != ["2023M12"] + [f"2024M{month:02d}" for month in range(1, 13)]:
            raise AssertionError(f"Unexpected invariance window for {level}")
        gaps[level] = {}
        for period in common_periods:
            gap = yoy_by_group["q1"][period] - yoy_by_group["q5"][period]
            gaps[level][period] = gap
            monthly_rows.append(
                {
                    "period": period.replace("M", "-"),
                    "classification_level": level,
                    "component_count": len(next(iter(weights_by_level_group[level]["q1"].values()))),
                    "q1_yoy_pct": f"{yoy_by_group['q1'][period]:.10f}",
                    "q5_yoy_pct": f"{yoy_by_group['q5'][period]:.10f}",
                    "q1_minus_q5_pp": f"{gap:.10f}",
                }
            )

    level_order = list(level_prices)
    periods = sorted(next(iter(gaps.values())))
    reference = np.asarray([gaps[level_order[0]][period] for period in periods])
    reference_rms = float(sqrt(float(np.mean(reference**2))))
    if reference_rms == 0.0:
        raise AssertionError("Seven-group reference gap has zero RMS")
    comparisons = (
        (level_order[0], level_order[1]),
        (level_order[0], level_order[2]),
        (level_order[1], level_order[2]),
    )
    summary_rows: list[dict[str, object]] = []
    relative_values: list[float] = []
    for level_a, level_b in comparisons:
        series_a = np.asarray([gaps[level_a][period] for period in periods])
        series_b = np.asarray([gaps[level_b][period] for period in periods])
        difference_rms = float(sqrt(float(np.mean((series_a - series_b) ** 2))))
        relative = difference_rms / reference_rms
        relative_values.append(relative)
        summary_rows.append(
            {
                "comparison": f"{level_a} vs {level_b}",
                "months_compared": len(periods),
                "common_start": periods[0].replace("M", "-"),
                "common_end": periods[-1].replace("M", "-"),
                "level_a_mean_gap_pp": f"{float(np.mean(series_a)):.10f}",
                "level_b_mean_gap_pp": f"{float(np.mean(series_b)):.10f}",
                "reference_7_rms_gap_pp": f"{reference_rms:.10f}",
                "pairwise_difference_rms_pp": f"{difference_rms:.10f}",
                "relative_rms_difference": f"{relative:.10f}",
                "stability_threshold": "0.2000000000",
                "pass": str(relative < 0.20).lower(),
                "notes": (
                    "Fine-level quintile weights equal HIES seven-group shares "
                    "times official within-group shares."
                ),
            }
        )
    overall_relative = max(relative_values)
    overall_pass = overall_relative < 0.20
    summary_rows.append(
        {
            "comparison": "OVERALL_MAX_PAIRWISE",
            "months_compared": len(periods),
            "common_start": periods[0].replace("M", "-"),
            "common_end": periods[-1].replace("M", "-"),
            "level_a_mean_gap_pp": "",
            "level_b_mean_gap_pp": "",
            "reference_7_rms_gap_pp": f"{reference_rms:.10f}",
            "pairwise_difference_rms_pp": "",
            "relative_rms_difference": f"{overall_relative:.10f}",
            "stability_threshold": "0.2000000000",
            "pass": str(overall_pass).lower(),
            "notes": (
                "Pass requires the largest of the three pairwise relative RMS "
                "differences to be strictly below 20 percent."
            ),
        }
    )

    if write_outputs:
        write_csv(
            ROOT / "results" / "quintile_level_invariance_monthly.csv",
            monthly_rows,
            [
                "period",
                "classification_level",
                "component_count",
                "q1_yoy_pct",
                "q5_yoy_pct",
                "q1_minus_q5_pp",
            ],
        )
        write_csv(
            ROOT / "results" / "quintile_level_weight_audit.csv",
            weight_audit_rows,
            [
                "classification_level",
                "year",
                "group",
                "component_count",
                "weight_sum",
                "max_parent_recovery_abs_difference",
            ],
        )
        write_csv(
            ROOT / "results" / "tables" / "table_04_level_invariance.csv",
            summary_rows,
            [
                "comparison",
                "months_compared",
                "common_start",
                "common_end",
                "level_a_mean_gap_pp",
                "level_b_mean_gap_pp",
                "reference_7_rms_gap_pp",
                "pairwise_difference_rms_pp",
                "relative_rms_difference",
                "stability_threshold",
                "pass",
                "notes",
            ],
        )
        _refresh_results_manifest(
            {
                "gate_a_level_invariance_pass": overall_pass,
                "gate_a_level_invariance_relative_max": round(overall_relative, 10),
                "quantitative_quintile_claim_allowed": overall_pass,
                "diagnostic_next_step": (
                    "continue_quintile_analysis_with_gate_a_limitation"
                    if overall_pass
                    else "restrict_quintile_results_to_qualitative_claims"
                ),
            }
        )
    return {
        "pass": overall_pass,
        "threshold": 0.20,
        "months_compared": len(periods),
        "common_start": periods[0],
        "common_end": periods[-1],
        "reference_7_rms_gap_pp": reference_rms,
        "overall_relative_rms_difference": overall_relative,
        "pairwise_rows": summary_rows[:-1],
        "level_gap_summary": {
            level: {
                "mean_gap_pp": float(fmean(gaps[level].values())),
                "rms_gap_pp": float(
                    sqrt(fmean(value * value for value in gaps[level].values()))
                ),
                "max_abs_gap_pp": max(abs(value) for value in gaps[level].values()),
            }
            for level in level_order
        },
    }


def _comparison_rows(
    reconstructed: Mapping[str, float],
    official: Mapping[str, float],
    *,
    start: str,
    end: str,
    threshold: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for period in sorted(set(reconstructed) & set(official)):
        if not start <= period <= end:
            continue
        difference = float(reconstructed[period]) - float(official[period])
        rows.append(
            {
                "period": period.replace("M", "-"),
                "reconstructed_yoy_pct": f"{reconstructed[period]:.10f}",
                "official_yoy_pct": f"{official[period]:.10f}",
                "difference_pp": f"{difference:.10f}",
                "absolute_difference_pp": f"{abs(difference):.10f}",
                "monthly_pass": str(abs(difference) < threshold).lower(),
            }
        )
    if not rows:
        raise ValueError("No comparable external-validation periods")
    return rows


def _summary(
    diagnostic_id: str,
    level: str,
    rows: list[dict[str, object]],
    *,
    threshold: float,
    note: str,
    gate_defining: bool = False,
) -> dict[str, object]:
    differences = [float(row["absolute_difference_pp"]) for row in rows]
    worst_index = max(range(len(rows)), key=differences.__getitem__)
    maximum = differences[worst_index]
    return {
        "diagnostic_id": diagnostic_id,
        "classification_level": level,
        "periods_compared": len(rows),
        "max_absolute_difference_pp": f"{maximum:.10f}",
        "mean_absolute_difference_pp": f"{fmean(differences):.10f}",
        "worst_period": rows[worst_index]["period"],
        "threshold_pp": f"{threshold:.10f}",
        "gate_defining": str(gate_defining).lower(),
        "gate_pass": str(maximum < threshold).lower(),
        "notes": note,
    }


def _legacy_diagnostic_summary(
    diagnostic_id: str,
    description: str,
    reconstructed: Mapping[str, float],
    official: Mapping[str, float],
    *,
    note: str,
) -> dict[str, object]:
    """Recreate the six diagnostics attached to the recorded Gate B baseline."""
    rows = _comparison_rows(
        reconstructed,
        official,
        start=GATE_B_START,
        end=GATE_A_END,
        threshold=LEGACY_GATE_B_THRESHOLD_PP,
    )
    differences = [float(row["absolute_difference_pp"]) for row in rows]
    worst_index = max(range(len(rows)), key=differences.__getitem__)
    maximum = differences[worst_index]
    return {
        "diagnostic_id": diagnostic_id,
        "description": description,
        "months_compared": len(rows),
        "max_absolute_difference_pp": f"{maximum:.10f}",
        "mean_absolute_difference_pp": f"{fmean(differences):.10f}",
        "worst_period": rows[worst_index]["period"],
        "threshold_pp": f"{LEGACY_GATE_B_THRESHOLD_PP:.10f}",
        "gate_pass": str(maximum < LEGACY_GATE_B_THRESHOLD_PP).lower(),
        "notes": note,
    }


def _annual_average_yoy(series: Mapping[str, float]) -> dict[str, float]:
    means: dict[int, float] = {}
    for year in range(2018, 2026):
        values = [
            float(series[f"{year}M{month:02d}"])
            for month in range(1, 13)
            if f"{year}M{month:02d}" in series
        ]
        if len(values) == 12:
            means[year] = fmean(values)
    return {
        str(year): (means[year] / means[year - 1] - 1.0) * 100.0
        for year in sorted(means)
        if year - 1 in means
    }


def _legacy_ratio_of_weighted_levels(
    category_series: Mapping[str, Mapping[str, float]],
    weights_by_year: Mapping[int, Mapping[str, float]],
    *,
    start_link_period: str,
    end: str,
    initial_value: float = 100.0,
) -> dict[str, float]:
    """Reproduce the superseded Gate A formula for a transparent audit.

    This is diagnostic only.  It is retained here, not in the public index
    module, so the pre-correction result remains exactly reproducible without
    presenting the formula as an admissible CPI estimator.
    """

    output = {start_link_period: float(initial_value)}
    previous_link_value = float(initial_value)
    for year in range(int(start_link_period[:4]) + 1, int(end[:4]) + 1):
        weights = weights_by_year[year]
        previous_december = f"{year - 1}M12"
        denominator = sum(
            float(weight) * float(category_series[code][previous_december])
            for code, weight in weights.items()
            if float(weight) > 0
        )
        for month in range(1, 13):
            period = f"{year}M{month:02d}"
            if period > end:
                break
            numerator = sum(
                float(weight) * float(category_series[code][period])
                for code, weight in weights.items()
                if float(weight) > 0
            )
            output[period] = previous_link_value * numerator / denominator
        december = f"{year}M12"
        if december in output:
            previous_link_value = output[december]
    return output


def _current_item_to_top_weight_error(
    raw_dir: Path,
    top_weights: Mapping[int, Mapping[str, float]],
) -> float:
    ranges = [
        (1, 171),
        (172, 194),
        (195, 240),
        (241, 270),
        (271, 291),
        (292, 339),
        (340, 368),
    ]
    differences: list[float] = []
    for year in (2023, 2024, 2025):
        weights = read_official_cpi_weights(raw_dir / WEIGHT_FILES[year])
        aggregates: list[float] = []
        for lower, upper in ranges:
            aggregates.append(
                sum(
                    value
                    for code, value in weights.items()
                    if code.startswith("I") and lower <= int(code[1:]) <= upper
                )
            )
        aggregates[0] += weights.get("VEGETABLES", 0.0)
        aggregates[0] += weights.get("FRUIT", 0.0)
        differences.extend(
            abs(aggregates[index] - top_weights[year][f"CPI0{index + 1}"])
            * 1000.0
            for index in range(7)
        )
    return max(differences)


def _machine_format_precision(raw_dir: Path) -> dict[str, object]:
    """Audit the two non-default machine exports for hidden precision."""

    xml_bytes = (raw_dir / "cpi_item_groups.xml").read_bytes()
    xml_values = [
        match.strip()
        for match in re.findall(rb"(?<=<value>)[^<]*(?=</value>)", xml_bytes)
        if re.fullmatch(rb"-?\d+(?:\.\d+)?", match.strip())
    ]

    px_bytes = (raw_dir / "cpi_item_groups.px").read_bytes()
    if b"DATA=" not in px_bytes:
        raise AssertionError("PXFile export does not contain a DATA section")
    px_values = re.findall(
        rb"(?<![A-Za-z0-9])-?\d+(?:\.\d+)?(?![A-Za-z0-9])",
        px_bytes.split(b"DATA=", 1)[1],
    )

    if Counter(xml_values) != Counter(px_values):
        raise AssertionError("XML and PXFile numeric observations differ")

    def decimal_places(value: bytes) -> int:
        return len(value.rsplit(b".", 1)[1]) if b"." in value else 0

    digits = [decimal_places(value) for value in xml_values]
    if not digits:
        raise AssertionError("Machine-format precision audit found no values")
    return {
        "numeric_observations": len(xml_values),
        "max_decimal_places": max(digits),
        "more_than_two": sum(value > 2 for value in digits),
        "identical_multiset": True,
    }


def _rounding_monte_carlo(
    category_series: Mapping[str, Mapping[str, float]],
    weights_by_year: Mapping[int, Mapping[str, float]],
    official_series: Mapping[str, float],
    observed_maximum: float,
    *,
    replications: int = MONTE_CARLO_REPLICATIONS,
    seed: int = MONTE_CARLO_SEED,
) -> dict[str, object]:
    """Simulate independently rounded component and official CPI levels."""

    if replications <= 0:
        raise ValueError("Monte Carlo replications must be positive")
    periods = ["2017M12"] + [
        f"{year}M{month:02d}"
        for year in range(2018, 2026)
        for month in range(1, 13)
    ]
    codes = sorted(category_series)
    if not codes:
        raise ValueError("No component series supplied to rounding simulation")
    for period in periods:
        if period not in official_series or any(
            period not in category_series[code] for code in codes
        ):
            raise ValueError(f"Missing Monte Carlo source value for {period}")
    for year in range(2018, 2026):
        if set(weights_by_year[year]) != set(codes):
            raise ValueError(f"Monte Carlo weight codes differ in {year}")

    component_base = np.asarray(
        [[float(category_series[code][period]) for period in periods] for code in codes],
        dtype=np.float64,
    )
    official_base = np.asarray(
        [float(official_series[period]) for period in periods], dtype=np.float64
    )
    period_index = {period: index for index, period in enumerate(periods)}
    maxima = np.empty(replications, dtype=np.float64)
    rng = np.random.default_rng(seed)

    for batch_start in range(0, replications, MONTE_CARLO_BATCH_SIZE):
        batch_end = min(batch_start + MONTE_CARLO_BATCH_SIZE, replications)
        batch_size = batch_end - batch_start
        components = component_base[np.newaxis, :, :] + rng.uniform(
            -ROUNDING_HALF_WIDTH,
            ROUNDING_HALF_WIDTH,
            size=(batch_size, len(codes), len(periods)),
        )
        official = official_base[np.newaxis, :] + rng.uniform(
            -ROUNDING_HALF_WIDTH,
            ROUNDING_HALF_WIDTH,
            size=(batch_size, len(periods)),
        )
        reconstructed = np.empty((batch_size, len(periods)), dtype=np.float64)
        reconstructed[:, 0] = 100.0
        previous_link = reconstructed[:, 0].copy()

        for year in range(2018, 2026):
            weights = np.asarray(
                [float(weights_by_year[year][code]) for code in codes],
                dtype=np.float64,
            )
            previous_december_index = period_index[f"{year - 1}M12"]
            month_indices = np.asarray(
                [period_index[f"{year}M{month:02d}"] for month in range(1, 13)]
            )
            relatives = (
                components[:, :, month_indices]
                / components[:, :, previous_december_index, np.newaxis]
            )
            links = np.sum(
                relatives * weights[np.newaxis, :, np.newaxis],
                axis=1,
            )
            reconstructed[:, month_indices] = (
                previous_link[:, np.newaxis] * links
            )
            previous_link = reconstructed[:, month_indices[-1]].copy()

        reconstructed_yoy = 100.0 * (
            reconstructed[:, 12:] / reconstructed[:, :-12] - 1.0
        )
        official_yoy = 100.0 * (official[:, 12:] / official[:, :-12] - 1.0)
        maxima[batch_start:batch_end] = np.max(
            np.abs(reconstructed_yoy - official_yoy), axis=1
        )

    median, percentile_95, percentile_99 = np.quantile(
        maxima, [0.50, 0.95, 0.99], method="linear"
    )
    observed_percentile = 100.0 * float(np.mean(maxima <= observed_maximum))
    if observed_maximum <= percentile_95:
        interpretation = "rounding_sufficient_by_magnitude"
    elif observed_maximum > percentile_99:
        interpretation = "rounding_insufficient_by_magnitude"
    else:
        interpretation = "rounding_partially_explains_magnitude"
    return {
        "maxima": maxima,
        "mean": float(np.mean(maxima)),
        "median": float(median),
        "percentile_95": float(percentile_95),
        "percentile_99": float(percentile_99),
        "observed_maximum": float(observed_maximum),
        "observed_percentile": observed_percentile,
        "interpretation": interpretation,
        "replications": replications,
        "seed": seed,
    }


def _ljung_box(values: np.ndarray, lags: int) -> tuple[float, float, float]:
    """Return Ljung-Box Q, p-value, and lag-one autocorrelation."""

    n = len(values)
    if not 1 <= lags < n:
        raise ValueError("Ljung-Box lags must be between one and n - 1")
    centered = values - np.mean(values)
    denominator = float(np.dot(centered, centered))
    if denominator <= 0:
        raise ValueError("Ljung-Box requires a nonconstant series")
    autocorrelations = np.asarray(
        [
            float(np.dot(centered[lag:], centered[:-lag]) / denominator)
            for lag in range(1, lags + 1)
        ]
    )
    lag_numbers = np.arange(1, lags + 1, dtype=np.float64)
    statistic = float(
        n
        * (n + 2)
        * np.sum(autocorrelations**2 / (n - lag_numbers))
    )
    return statistic, float(stats.chi2.sf(statistic, lags)), float(
        autocorrelations[0]
    )


def _format_p_value(value: float) -> str:
    return f"{value:.10e}" if value < 1e-9 else f"{value:.10f}"


def _time_structure_diagnostics(
    monthly: list[dict[str, object]],
) -> dict[str, object]:
    """Test trend, autocorrelation, and mean bias in Gate A errors."""

    signed = np.asarray(
        [float(row["difference_pp"]) for row in monthly], dtype=np.float64
    )
    absolute = np.abs(signed)
    time_index = np.arange(len(monthly), dtype=np.float64)
    trend = stats.linregress(time_index, absolute)
    mean_test = stats.ttest_1samp(signed, popmean=0.0)
    mean_standard_error = float(np.std(signed, ddof=1) / np.sqrt(len(signed)))
    ljung_box_statistic, ljung_box_p, lag_one = _ljung_box(
        signed, LJUNG_BOX_LAGS
    )
    worst_index = int(np.argmax(absolute))
    rows = [
        {
            "diagnostic_id": "ABSOLUTE_ERROR_TIME_TREND",
            "series": "absolute year-over-year difference",
            "estimate": f"{trend.slope:.10f}",
            "standard_error": f"{trend.stderr:.10f}",
            "test_statistic": f"{(trend.slope / trend.stderr):.10f}",
            "df_or_lags": str(len(signed) - 2),
            "p_value": _format_p_value(float(trend.pvalue)),
            "significant_0_05": str(trend.pvalue < 0.05).lower(),
            "notes": "OLS slope in percentage points per month; two-sided t test.",
        },
        {
            "diagnostic_id": "SIGNED_ERROR_LJUNG_BOX_12",
            "series": "signed year-over-year difference",
            "estimate": f"{lag_one:.10f}",
            "standard_error": "",
            "test_statistic": f"{ljung_box_statistic:.10f}",
            "df_or_lags": str(LJUNG_BOX_LAGS),
            "p_value": _format_p_value(ljung_box_p),
            "significant_0_05": str(ljung_box_p < 0.05).lower(),
            "notes": "Estimate is lag-one autocorrelation; Q test uses 12 monthly lags.",
        },
        {
            "diagnostic_id": "MEAN_SIGNED_ERROR",
            "series": "signed year-over-year difference",
            "estimate": f"{float(np.mean(signed)):.10f}",
            "standard_error": f"{mean_standard_error:.10f}",
            "test_statistic": f"{float(mean_test.statistic):.10f}",
            "df_or_lags": str(len(signed) - 1),
            "p_value": _format_p_value(float(mean_test.pvalue)),
            "significant_0_05": str(float(mean_test.pvalue) < 0.05).lower(),
            "notes": "Two-sided one-sample t test against zero; estimate is percentage points.",
        },
        {
            "diagnostic_id": "MAXIMUM_ABSOLUTE_ERROR_LOCATION",
            "series": "absolute year-over-year difference",
            "estimate": str(worst_index + 1),
            "standard_error": "",
            "test_statistic": "",
            "df_or_lags": str(len(signed)),
            "p_value": "",
            "significant_0_05": "",
            "notes": (
                f"Maximum occurs at {monthly[worst_index]['period']}, observation "
                f"{worst_index + 1} of {len(signed)}; "
                f"{len(signed) - worst_index - 1} months follow it."
            ),
        },
    ]
    series_rows = [
        {
            "period": row["period"],
            "time_index": index,
            "signed_difference_pp": f"{signed[index]:.10f}",
            "absolute_difference_pp": f"{absolute[index]:.10f}",
            "fitted_absolute_difference_pp": f"{(trend.intercept + trend.slope * index):.10f}",
        }
        for index, row in enumerate(monthly)
    ]
    return {
        "rows": rows,
        "series_rows": series_rows,
        "trend_slope": float(trend.slope),
        "trend_intercept": float(trend.intercept),
        "trend_p_value": float(trend.pvalue),
        "ljung_box_p_value": ljung_box_p,
        "mean_p_value": float(mean_test.pvalue),
        "worst_observation": worst_index + 1,
        "months_after_worst": len(signed) - worst_index - 1,
        "requires_method_review": any(
            p_value < 0.05
            for p_value in (
                float(trend.pvalue),
                ljung_box_p,
                float(mean_test.pvalue),
            )
        ),
    }


def _hierarchical_rounding_validation(
    classification_level: str,
    reconstructed: Mapping[str, float],
    official: Mapping[str, float],
    weights_by_year: Mapping[int, Mapping[str, float]],
    yoy_rows: list[dict[str, object]],
    *,
    anchor_period: str,
    level_start: str,
    level_end: str,
) -> dict[str, object]:
    """Apply the preregistered level and growth rounding-error criteria."""

    if anchor_period not in reconstructed or anchor_period not in official:
        raise ValueError(f"Missing hierarchy anchor period {anchor_period}")
    scale = float(official[anchor_period]) / float(reconstructed[anchor_period])
    periods = [
        period
        for period in sorted(set(reconstructed) & set(official))
        if level_start <= period <= level_end
    ]
    if not periods:
        raise ValueError(f"No level periods for {classification_level}")

    level_errors = np.asarray(
        [scale * float(reconstructed[p]) - float(official[p]) for p in periods],
        dtype=np.float64,
    )
    sigma_r = ROUNDING_HALF_WIDTH / sqrt(3.0)

    def sigma_level(period: str) -> float:
        year = int(period[:4])
        weights = weights_by_year[year]
        return sigma_r * sqrt(
            sum(float(weight) ** 2 for weight in weights.values()) + 1.0
        )

    level_sigmas = np.asarray([sigma_level(period) for period in periods])
    level_rmse = float(sqrt(float(np.mean(level_errors**2))))
    level_threshold = 3.0 * float(sqrt(float(np.mean(level_sigmas**2))))

    signed_yoy = np.asarray(
        [float(row["difference_pp"]) for row in yoy_rows], dtype=np.float64
    )
    yoy_sigmas = []
    for row in yoy_rows:
        period = str(row["period"]).replace("-", "M")
        previous = f"{int(period[:4]) - 1}{period[4:]}"
        yoy_sigmas.append(
            100.0
            / float(official[previous])
            * sqrt(2.0)
            * sigma_level(period)
        )
    yoy_sigmas_array = np.asarray(yoy_sigmas, dtype=np.float64)
    yoy_rmse = float(sqrt(float(np.mean(signed_yoy**2))))
    yoy_threshold = 3.0 * float(sqrt(float(np.mean(yoy_sigmas_array**2))))

    trend = stats.linregress(
        np.arange(len(signed_yoy), dtype=np.float64), np.abs(signed_yoy)
    )
    mean_test = stats.ttest_1samp(signed_yoy, popmean=0.0)
    level_pass = level_rmse < level_threshold
    yoy_pass = yoy_rmse < yoy_threshold
    trend_pass = float(trend.pvalue) > 0.05
    mean_pass = float(mean_test.pvalue) > 0.05
    maximum = float(np.max(np.abs(signed_yoy)))
    return {
        "classification_level": classification_level,
        "component_count": len(next(iter(weights_by_year.values()))),
        "level_periods": len(periods),
        "level_rmse_index_points": f"{level_rmse:.10f}",
        "three_sigma_level_threshold": f"{level_threshold:.10f}",
        "level_rmse_pass": str(level_pass).lower(),
        "yoy_periods": len(yoy_rows),
        "yoy_rmse_pp": f"{yoy_rmse:.10f}",
        "three_sigma_yoy_threshold_pp": f"{yoy_threshold:.10f}",
        "yoy_rmse_pass": str(yoy_pass).lower(),
        "absolute_error_trend_p_value": _format_p_value(float(trend.pvalue)),
        "no_absolute_error_trend_pass": str(trend_pass).lower(),
        "mean_error_p_value": _format_p_value(float(mean_test.pvalue)),
        "zero_mean_error_pass": str(mean_pass).lower(),
        "max_absolute_yoy_difference_pp": f"{maximum:.10f}",
        "hard_002pp_gate_pass": str(maximum < GATE_A_THRESHOLD_PP).lower(),
        "hierarchical_validation_pass": str(
            level_pass and yoy_pass and trend_pass and mean_pass
        ).lower(),
        "notes": (
            "Three-sigma criteria use independent Uniform(-0.005,+0.005) "
            "publication errors in component and official index levels; the "
            "0.02 pp maximum criterion remains the hard Gate A rule."
        ),
    }


def _write_error_time_pdf(
    path: Path,
    time_structure: Mapping[str, object],
    threshold: float,
) -> None:
    """Write the preregistered absolute-error time plot as vector PDF."""

    series_rows = list(time_structure["series_rows"])
    absolute = [float(row["absolute_difference_pp"]) for row in series_rows]
    fitted = [float(row["fitted_absolute_difference_pp"]) for row in series_rows]
    periods = [str(row["period"]) for row in series_rows]
    worst_index = max(range(len(absolute)), key=absolute.__getitem__)

    path.parent.mkdir(parents=True, exist_ok=True)
    page_width, page_height = landscape(letter)
    pdf = canvas.Canvas(
        str(path), pagesize=(page_width, page_height), invariant=1
    )
    pdf.setTitle("Gate A absolute year-over-year reconstruction error")
    pdf.setFont("Helvetica-Bold", 15)
    pdf.drawString(54, page_height - 48, "Gate A absolute year-over-year reconstruction error")
    pdf.setFont("Helvetica", 9)
    pdf.setFillColor(HexColor("#4B5563"))
    pdf.drawString(
        54,
        page_height - 64,
        "Official seven-group weights; 85 monthly comparisons, 2018-12 to 2025-12",
    )

    left, right, bottom, top = 70.0, page_width - 34.0, 76.0, page_height - 92.0
    plot_width, plot_height = right - left, top - bottom
    y_top = max(0.04, ceil(max(absolute) / 0.01) * 0.01)

    def x_position(index: int) -> float:
        return left + plot_width * index / (len(absolute) - 1)

    def y_position(value: float) -> float:
        return bottom + plot_height * value / y_top

    pdf.setStrokeColor(HexColor("#9CA3AF"))
    pdf.setFillColor(HexColor("#374151"))
    pdf.setLineWidth(0.7)
    pdf.line(left, bottom, right, bottom)
    pdf.line(left, bottom, left, top)
    for tick in np.arange(0.0, y_top + 0.0001, 0.01):
        y = y_position(float(tick))
        pdf.setStrokeColor(HexColor("#E5E7EB"))
        pdf.line(left, y, right, y)
        pdf.setFillColor(HexColor("#374151"))
        pdf.setFont("Helvetica", 8)
        pdf.drawRightString(left - 8, y - 3, f"{tick:.2f}")
    for index in range(0, len(periods), 12):
        x = x_position(index)
        pdf.setStrokeColor(HexColor("#9CA3AF"))
        pdf.line(x, bottom, x, bottom - 4)
        pdf.saveState()
        pdf.translate(x + 2, bottom - 10)
        pdf.rotate(-35)
        pdf.setFillColor(HexColor("#374151"))
        pdf.setFont("Helvetica", 7)
        if index == 0:
            pdf.drawString(0, 0, periods[index])
        else:
            pdf.drawRightString(0, 0, periods[index])
        pdf.restoreState()
    pdf.setFont("Helvetica", 8)
    pdf.setFillColor(HexColor("#374151"))
    pdf.drawCentredString((left + right) / 2, 24, "Month")
    pdf.saveState()
    pdf.translate(20, (bottom + top) / 2)
    pdf.rotate(90)
    pdf.drawCentredString(0, 0, "Absolute difference (percentage points)")
    pdf.restoreState()

    pdf.setDash(4, 3)
    pdf.setStrokeColor(HexColor("#6B7280"))
    threshold_y = y_position(threshold)
    pdf.line(left, threshold_y, right, threshold_y)
    pdf.setDash()
    pdf.setFont("Helvetica", 7)
    pdf.setFillColor(HexColor("#6B7280"))
    pdf.drawRightString(
        right, threshold_y + 4, f"Current {threshold:.2f} pp threshold"
    )

    transition_period = "2023-01"
    if transition_period in periods:
        transition_x = x_position(periods.index(transition_period))
        pdf.setDash(2, 2)
        pdf.setStrokeColor(HexColor("#7C3AED"))
        pdf.setLineWidth(1.0)
        pdf.line(transition_x, bottom, transition_x, top)
        pdf.setDash()
        pdf.setFillColor(HexColor("#6D28D9"))
        pdf.setFont("Helvetica", 7)
        pdf.drawString(transition_x + 4, top - 10, "110-base transition: 2023-01")

    pdf.setStrokeColor(HexColor("#2563EB"))
    pdf.setLineWidth(1.2)
    observed_path = pdf.beginPath()
    observed_path.moveTo(x_position(0), y_position(absolute[0]))
    for index, value in enumerate(absolute[1:], start=1):
        observed_path.lineTo(x_position(index), y_position(value))
    pdf.drawPath(observed_path)
    pdf.setFillColor(HexColor("#2563EB"))
    for index, value in enumerate(absolute):
        pdf.circle(x_position(index), y_position(value), 1.5, stroke=0, fill=1)

    pdf.setStrokeColor(HexColor("#DC2626"))
    pdf.setLineWidth(1.4)
    pdf.line(
        x_position(0),
        y_position(fitted[0]),
        x_position(len(fitted) - 1),
        y_position(fitted[-1]),
    )
    worst_x, worst_y = x_position(worst_index), y_position(absolute[worst_index])
    pdf.setFillColor(HexColor("#111827"))
    pdf.setFont("Helvetica-Bold", 8)
    pdf.drawString(
        min(worst_x + 6, right - 115),
        min(worst_y + 7, top - 8),
        f"Max {absolute[worst_index]:.5f} pp ({periods[worst_index]})",
    )

    pdf.setFont("Helvetica", 8)
    pdf.setFillColor(HexColor("#374151"))
    pdf.drawString(
        left,
        42,
        "Blue: observed absolute error    Red: OLS time trend    Gray dashed: current hard threshold",
    )
    pdf.drawRightString(
        right,
        42,
        "Slope p={:.4f} | Ljung-Box(12) p={:.2e} | Mean-error p={:.4f}".format(
            time_structure["trend_p_value"],
            time_structure["ljung_box_p_value"],
            time_structure["mean_p_value"],
        ),
    )
    pdf.showPage()
    pdf.save()


def _refresh_results_manifest(updates: Mapping[str, object] | None = None) -> None:
    """Refresh file hashes while preserving results metadata from prior stages."""

    manifest_path = ROOT / "results" / "results_manifest.json"
    if manifest_path.exists():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        payload = {}
    if updates:
        payload.update(updates)
    files = sorted(
        path
        for path in (ROOT / "results").rglob("*")
        if path.is_file() and path.name != "results_manifest.json"
    )
    payload["files"] = [
        {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in files
    ]
    payload["generated_at"] = "2026-08-09"
    write_json(manifest_path, payload)


def _write_gate_a_outputs(
    monthly: list[dict[str, object]],
    diagnostics: list[dict[str, object]],
    method_review: list[dict[str, object]],
    hierarchy: list[dict[str, object]],
    rounding: Mapping[str, object],
    time_structure: Mapping[str, object],
) -> None:
    write_csv(
        ROOT / "results" / "gate_a_monthly.csv",
        monthly,
        [
            "period",
            "reconstructed_yoy_pct",
            "official_yoy_pct",
            "difference_pp",
            "absolute_difference_pp",
            "monthly_pass",
        ],
    )
    write_csv(
        ROOT / "results" / "gate_a_diagnostics.csv",
        diagnostics,
        [
            "diagnostic_id",
            "classification_level",
            "periods_compared",
            "max_absolute_difference_pp",
            "mean_absolute_difference_pp",
            "worst_period",
            "threshold_pp",
            "gate_defining",
            "gate_pass",
            "notes",
        ],
    )
    write_csv(
        ROOT / "results" / "gate_a_method_review.csv",
        method_review,
        [
            "method_id",
            "status",
            "official_evidence",
            "aggregation_formula",
            "max_absolute_difference_pp",
            "worst_period",
            "conclusion",
        ],
    )
    write_csv(
        ROOT / "results" / "gate_a_hierarchical_validation.csv",
        hierarchy,
        [
            "classification_level",
            "component_count",
            "level_periods",
            "level_rmse_index_points",
            "three_sigma_level_threshold",
            "level_rmse_pass",
            "yoy_periods",
            "yoy_rmse_pp",
            "three_sigma_yoy_threshold_pp",
            "yoy_rmse_pass",
            "absolute_error_trend_p_value",
            "no_absolute_error_trend_pass",
            "mean_error_p_value",
            "zero_mean_error_pass",
            "max_absolute_yoy_difference_pp",
            "hard_002pp_gate_pass",
            "hierarchical_validation_pass",
            "notes",
        ],
    )
    write_csv(
        ROOT / "results" / "gate_a_rounding_monte_carlo.csv",
        [
            {
                "simulation": index,
                "max_absolute_yoy_difference_pp": f"{float(value):.10f}",
            }
            for index, value in enumerate(rounding["maxima"], start=1)
        ],
        ["simulation", "max_absolute_yoy_difference_pp"],
    )
    write_csv(
        ROOT / "results" / "gate_a_rounding_summary.csv",
        [
            {
                "random_seed": rounding["seed"],
                "replications": rounding["replications"],
                "rounding_half_width_index_points": f"{ROUNDING_HALF_WIDTH:.10f}",
                "observed_max_absolute_yoy_difference_pp": f"{rounding['observed_maximum']:.10f}",
                "simulated_mean_pp": f"{rounding['mean']:.10f}",
                "simulated_median_pp": f"{rounding['median']:.10f}",
                "simulated_percentile_95_pp": f"{rounding['percentile_95']:.10f}",
                "simulated_percentile_99_pp": f"{rounding['percentile_99']:.10f}",
                "observed_percentile": f"{rounding['observed_percentile']:.10f}",
                "interpretation": rounding["interpretation"],
                "time_structure_requires_method_review": str(
                    time_structure["requires_method_review"]
                ).lower(),
                "next_step": "report_gate_a_and_run_level_invariance_check_if_failed",
            }
        ],
        [
            "random_seed",
            "replications",
            "rounding_half_width_index_points",
            "observed_max_absolute_yoy_difference_pp",
            "simulated_mean_pp",
            "simulated_median_pp",
            "simulated_percentile_95_pp",
            "simulated_percentile_99_pp",
            "observed_percentile",
            "interpretation",
            "time_structure_requires_method_review",
            "next_step",
        ],
    )
    write_csv(
        ROOT / "results" / "gate_a_time_structure.csv",
        list(time_structure["rows"]),
        [
            "diagnostic_id",
            "series",
            "estimate",
            "standard_error",
            "test_statistic",
            "df_or_lags",
            "p_value",
            "significant_0_05",
            "notes",
        ],
    )
    write_csv(
        ROOT / "results" / "gate_a_error_time.csv",
        list(time_structure["series_rows"]),
        [
            "period",
            "time_index",
            "signed_difference_pp",
            "absolute_difference_pp",
            "fitted_absolute_difference_pp",
        ],
    )
    _write_error_time_pdf(
        ROOT / "results" / "figures" / "figure_01_gate_a_absolute_yoy_error.pdf",
        time_structure,
        GATE_A_THRESHOLD_PP,
    )
    _refresh_results_manifest(
        {
            "gate_a_pass": diagnostics[0]["gate_pass"] == "true",
            "gate_a_threshold_pp": GATE_A_THRESHOLD_PP,
            "gate_a_definition_aligned_start": GATE_A_START.replace("M", "-"),
            "rounding_monte_carlo_interpretation": rounding["interpretation"],
            "rounding_observed_percentile": round(
                float(rounding["observed_percentile"]), 10
            ),
            "time_structure_requires_method_review": time_structure[
                "requires_method_review"
            ],
            "official_method_source": "S6_CPI_METHOD pages 2-4",
            "three_round_limit_reached": True,
            "diagnostic_next_step": (
                "continue_after_gate_a_pass"
                if diagnostics[0]["gate_pass"] == "true"
                else "report_gate_a_and_run_level_invariance_check"
            ),
            "gate_a_worst_observation": time_structure["worst_observation"],
            "months_after_gate_a_worst": time_structure["months_after_worst"],
        },
    )


def gate_a(write_outputs: bool = True) -> dict[str, object]:
    """Run the hard official-weight reconstruction gate."""
    gate_sources = {
        "S2_S4_CPI_BASIC_TOTAL",
        "S6_CPI_METHOD",
        "S7_CPI_BASE_COMPARISON",
        "S8_CPI_WEIGHTS_2024",
        "S9_CPI_WEIGHTS_2023",
        "S15_CPI_WEIGHTS_2018",
        "S16_CPI_WEIGHTS_2019",
        "S17_CPI_WEIGHTS_2020",
        "S18_CPI_WEIGHTS_2021",
        "S19_CPI_WEIGHTS_2022",
        "S20_CPI_WEIGHTS_2025",
        "S21_CPI_ITEM_GROUPS",
        "S22_CPI_BASE_COMPARISON_105_100",
        "S23_CPI_ITEM_GROUPS_XML",
        "S24_CPI_ITEM_GROUPS_PX",
    }
    verify_source_hashes(gate_sources)
    raw_dir = ROOT / "data" / "raw"

    top = select_cpi_top_categories(read_cpi_basic(raw_dir / "cpi_basic.xml"))
    official_yoy = year_over_year(top["official"])
    top_prices = {code: values for code, values in top.items() if code != "official"}
    top_weights = {
        year: read_official_cpi_top_weights(raw_dir / filename)
        for year, filename in WEIGHT_FILES.items()
    }
    top_index = laspeyres_annual_point_linked(
        top_prices,
        top_weights,
        start_link_period="2017M12",
        end=GATE_A_END,
    )
    top_yoy = year_over_year(top_index)
    monthly = _comparison_rows(
        top_yoy,
        official_yoy,
        start=GATE_A_START,
        end=GATE_A_END,
        threshold=GATE_A_THRESHOLD_PP,
    )
    legacy_monthly = _comparison_rows(
        year_over_year(
            _legacy_ratio_of_weighted_levels(
                top_prices,
                top_weights,
                start_link_period="2017M12",
                end=GATE_A_END,
            )
        ),
        official_yoy,
        start=GATE_A_START,
        end=GATE_A_END,
        threshold=GATE_A_THRESHOLD_PP,
    )
    method_review = []
    for method_id, status, evidence, formula, rows, conclusion in (
        (
            "OFFICIAL_DECEMBER_RELATIVES",
            "retained",
            "S6_CPI_METHOD pp.2-4: annual weights; December link; price-relative weighted arithmetic mean",
            "I[y,m]=I[y-1,12]*sum_i(w[i,y]*I[i,y,m]/I[i,y-1,12])",
            monthly,
            "Definition-aligned formula used for the final Gate A rerun.",
        ),
        (
            "RATIO_OF_WEIGHTED_LEVELS",
            "superseded",
            "No support in S6 for applying annual published weights as a ratio of two weighted level sums",
            "I[y,m]=I[y-1,12]*sum_i(w[i,y]*I[i,y,m])/sum_i(w[i,y]*I[i,y-1,12])",
            legacy_monthly,
            "Pre-correction implementation retained only as an audit comparator.",
        ),
    ):
        worst = max(rows, key=lambda row: float(row["absolute_difference_pp"]))
        method_review.append(
            {
                "method_id": method_id,
                "status": status,
                "official_evidence": evidence,
                "aggregation_formula": formula,
                "max_absolute_difference_pp": worst["absolute_difference_pp"],
                "worst_period": worst["period"],
                "conclusion": conclusion,
            }
        )
    diagnostics = [
        _summary(
            "A1_SEVEN_MAJOR_GROUPS_MONTHLY",
            "7 major groups",
            monthly,
            threshold=GATE_A_THRESHOLD_PP,
            gate_defining=True,
            note=(
                "Definition-aligned public-data reconstruction. Starts 2018-12 "
                "because 2018-01 through 2018-11 year-over-year comparisons cross "
                "the 100/105-base item-definition transition."
            ),
        )
    ]

    detailed = read_cpi_item_groups(raw_dir / "cpi_item_groups.json")
    middle_prices = {
        label: values for label, values in detailed.items() if re.match(r"^\d+\.", label)
    }
    if len(middle_prices) != 40:
        raise AssertionError(f"Expected 40 middle groups; found {len(middle_prices)}")
    middle_weights = {
        year: read_official_cpi_middle_weights(
            raw_dir / filename, middle_prices.keys()
        )
        for year, filename in WEIGHT_FILES.items()
    }
    middle_index = laspeyres_annual_point_linked(
        middle_prices,
        middle_weights,
        start_link_period="2017M12",
        end=GATE_A_END,
    )
    middle_yoy = year_over_year(middle_index)
    middle_rows = _comparison_rows(
        middle_yoy,
        official_yoy,
        start=GATE_A_START,
        end=GATE_A_END,
        threshold=GATE_A_THRESHOLD_PP,
    )
    diagnostics.append(
        _summary(
            "A2_FORTY_MIDDLE_GROUPS_MONTHLY",
            "40 middle groups",
            middle_rows,
            threshold=GATE_A_THRESHOLD_PP,
            note=(
                "Finer public classification; published indices and weights "
                "each retain two decimals."
            ),
        )
    )

    gate_series = select_cpi_gate_series(detailed)
    item_official = gate_series.pop("official")
    item_official_yoy = year_over_year(item_official)
    current_weights = {
        year: read_official_cpi_weights(raw_dir / WEIGHT_FILES[year])
        for year in (2023, 2024, 2025)
    }
    item_index = laspeyres_annual_point_linked(
        gate_series,
        current_weights,
        start_link_period="2022M12",
        end=GATE_A_END,
    )
    item_yoy = year_over_year(item_index)
    item_rows = _comparison_rows(
        item_yoy,
        item_official_yoy,
        start="2023M12",
        end=GATE_A_END,
        threshold=GATE_A_THRESHOLD_PP,
    )
    diagnostics.append(
        _summary(
            "A3_ITEM_GROUPS_MONTHLY",
            "302 fixed item groups plus vegetable and fruit aggregates",
            item_rows,
            threshold=GATE_A_THRESHOLD_PP,
            note=(
                "Finest common public level under the 110-base classification; "
                "vegetable and fruit item weights vary monthly, so their published "
                "aggregate indices and aggregate weights are used."
            ),
        )
    )

    transition_weights = dict(top_weights)
    transition_weights[2017] = read_prior_base_cpi_top_weights(
        raw_dir / "cpi_base_comparison_105_100.pdf"
    )
    transition_yoy = year_over_year(
        laspeyres_annual_point_linked(
            top_prices,
            transition_weights,
            start_link_period="2016M12",
            end=GATE_A_END,
        )
    )
    transition_rows = _comparison_rows(
        transition_yoy,
        official_yoy,
        start=GATE_B_START,
        end=GATE_A_END,
        threshold=GATE_A_THRESHOLD_PP,
    )
    diagnostics.append(
        _summary(
            "A4_FULL_PERIOD_BASE_TRANSITION",
            "7 major groups across the 100/105-base transition",
            transition_rows,
            threshold=GATE_A_THRESHOLD_PP,
            note=(
                "Diagnostic only. The first eleven 2018 year-over-year comparisons "
                "combine separately linked public classifications across a base change."
            ),
        )
    )

    annual_reconstructed = _annual_average_yoy(top_index)
    annual_official = _annual_average_yoy(top["official"])
    annual_rows = _comparison_rows(
        annual_reconstructed,
        annual_official,
        start="2019",
        end="2025",
        threshold=GATE_A_THRESHOLD_PP,
    )
    diagnostics.append(
        _summary(
            "A5_ANNUAL_AVERAGE_DIAGNOSTIC",
            "7 major groups; annual-average year-over-year",
            annual_rows,
            threshold=GATE_A_THRESHOLD_PP,
            note=(
                "Diagnostic only: the preregistered comparison frequency is monthly "
                "and was not revised."
            ),
        )
    )

    payload = json.loads((raw_dir / "cpi_item_groups.json").read_text(encoding="utf-8"))
    precision_values = sorted(
        {int(value) for value in payload["fmt"][: len(payload["col"])]}
    )
    weight_error = _current_item_to_top_weight_error(raw_dir, top_weights)
    diagnostics.append(
        {
            "diagnostic_id": "A6_PUBLICATION_PRECISION_AND_WEIGHT_PARSE",
            "classification_level": "source precision",
            "periods_compared": 449,
            "max_absolute_difference_pp": "",
            "mean_absolute_difference_pp": "",
            "worst_period": "",
            "threshold_pp": f"{GATE_A_THRESHOLD_PP:.10f}",
            "gate_defining": "false",
            "gate_pass": "false",
            "notes": (
                f"SDMX/JSON publishes format precision {precision_values} decimal "
                "places. Reaggregating parsed 2023-2025 item weights to seven groups "
                f"differs from printed top weights by at most {weight_error:.6f} per mille."
            ),
        }
    )

    hierarchy = [
        _hierarchical_rounding_validation(
            "7 major groups",
            top_index,
            top["official"],
            top_weights,
            monthly,
            anchor_period="2017M12",
            level_start="2018M01",
            level_end=GATE_A_END,
        ),
        _hierarchical_rounding_validation(
            "40 middle groups",
            middle_index,
            top["official"],
            middle_weights,
            middle_rows,
            anchor_period="2017M12",
            level_start="2018M01",
            level_end=GATE_A_END,
        ),
        _hierarchical_rounding_validation(
            "302 fixed item groups plus vegetable and fruit aggregates",
            item_index,
            item_official,
            current_weights,
            item_rows,
            anchor_period="2022M12",
            level_start="2023M01",
            level_end=GATE_A_END,
        ),
    ]

    machine_precision = _machine_format_precision(raw_dir)
    diagnostics.append(
        {
            "diagnostic_id": "A7_XML_AND_PXFILE_PRECISION",
            "classification_level": "449-series machine exports",
            "periods_compared": machine_precision["numeric_observations"],
            "max_absolute_difference_pp": "",
            "mean_absolute_difference_pp": "",
            "worst_period": "",
            "threshold_pp": f"{GATE_A_THRESHOLD_PP:.10f}",
            "gate_defining": "false",
            "gate_pass": "false",
            "notes": (
                "Official outmode=900 XML and outmode=989 PXFile contain "
                f"{machine_precision['numeric_observations']} numeric observations "
                f"each, have maximum precision {machine_precision['max_decimal_places']} "
                f"decimal places, contain {machine_precision['more_than_two']} values "
                "beyond two decimals, and have identical numeric-value multisets. "
                "PXFile DECIMALS=10 is a storage "
                "declaration; its published DATA values remain rounded to two decimals."
            ),
        }
    )

    maximum = max(float(row["absolute_difference_pp"]) for row in monthly)
    worst = max(monthly, key=lambda row: float(row["absolute_difference_pp"]))
    rounding = _rounding_monte_carlo(
        top_prices,
        top_weights,
        top["official"],
        maximum,
    )
    time_structure = _time_structure_diagnostics(monthly)
    passed = maximum < GATE_A_THRESHOLD_PP
    if write_outputs:
        _write_gate_a_outputs(
            monthly,
            diagnostics,
            method_review,
            hierarchy,
            rounding,
            time_structure,
        )
    return {
        "pass": passed,
        "threshold_pp": GATE_A_THRESHOLD_PP,
        "max_absolute_difference_pp": maximum,
        "worst_period": worst["period"],
        "periods_compared": len(monthly),
        "monthly": monthly,
        "diagnostics": diagnostics,
        "method_review": method_review,
        "hierarchy": hierarchy,
        "rounding": rounding,
        "time_structure": time_structure,
    }


def gate_b(write_outputs: bool = True) -> dict[str, object]:
    """Reproduce and decompose the preregistered HIES-weight discrepancy.

    The additive bridge is evaluated at the legacy baseline's worst month.
    It preserves the exact 13-parent-cell result, then replaces the public
    HIES proxy by official weights aggregated to the same seven groups and,
    finally, replaces fixed 2018 weights by official annual weights.  The
    remaining Gate A error is the residual.  Separate nonadditive diagnostics
    report the 19-cell refinement, exact imputed-rent exclusion, and the
    seven-versus-304 aggregation check.
    """
    verify_source_hashes()
    raw_dir = ROOT / "data" / "raw"
    hies_rows = read_hies_panel(raw_dir)
    imputed_rows = read_hies_imputed_rent_panel(raw_dir)
    parent_hies_rows = read_hies_parent_panel(raw_dir)
    concordance = read_concordance(ROOT / "config" / "concordance_hies_cpi.csv")
    current_weights, excluded_share, total_expenditure = aggregate_hies_weights(
        hies_rows, concordance, year=2018, group="general"
    )
    if abs(sum(current_weights.values()) - 1.0) > 1e-12:
        raise AssertionError("Gate B HIES weights do not sum to one")
    if excluded_share != 0.0:
        raise AssertionError("The selected public HIES concordance has unmatched expenditure")

    expenditure = {
        str(row["hies_code"]): float(row["expenditure"])
        for row in hies_rows
        if int(row["year"]) == 2018 and row["group"] == "general"
    }
    parent_expenditure = {
        str(row["hies_code"]): float(row["expenditure"])
        for row in parent_hies_rows
        if int(row["year"]) == 2018 and row["group"] == "general"
    }

    def normalized(values: Mapping[str, float]) -> dict[str, float]:
        total = sum(float(value) for value in values.values())
        if total <= 0:
            raise AssertionError("Gate B weight bridge has nonpositive total")
        output = {key: float(value) / total for key, value in sorted(values.items())}
        if abs(sum(output.values()) - 1.0) > 1e-12:
            raise AssertionError("Gate B normalized weights do not sum to one")
        return output

    def legacy_weights(exp: Mapping[str, float]) -> dict[str, float]:
        """Recreate the 13-parent-cell mapping used by the recorded baseline."""
        values = {
            "CPI01": exp["F01"] + exp["F11"],
            "CPI02": exp["F03"],
            "CPI03": exp.get("F04", exp.get("F04A", 0.0) + exp.get("F04B", 0.0)) + exp["F05"],
            "CPI04": (
                exp.get(
                    "F07",
                    exp.get("F07A", 0.0)
                    + exp.get("F07B", 0.0)
                    + exp.get("F07C", 0.0)
                    + exp.get("F07D", 0.0),
                )
                + exp["F08"]
            ),
            "CPI05": exp["F06"],
            "CPI06": (
                exp.get(
                    "F09",
                    exp.get("F09A", 0.0)
                    + exp.get("F09B", 0.0)
                    + exp.get("F09C", 0.0)
                    + exp.get("F09D", 0.0),
                )
                + exp["F10"]
            ),
            "CPI07": exp["F02"] + exp["F12"] + exp.get("F13", 0.0),
        }
        return normalized(values)

    legacy = legacy_weights(parent_expenditure)
    imputed_record = next(
        row
        for row in imputed_rows
        if int(row["year"]) == 2018 and row["group"] == "general"
    )
    gross_imputed_rent = float(imputed_record["gross_imputed_rent"])
    without_imputed_expenditure = dict(parent_expenditure)
    without_imputed_expenditure["F04"] -= gross_imputed_rent
    if without_imputed_expenditure["F04"] < 0:
        raise AssertionError("Imputed rent exceeds published residential services")
    without_imputed = legacy_weights(without_imputed_expenditure)

    cpi = select_cpi_top_categories(read_cpi_basic(raw_dir / "cpi_basic.xml"))
    top_prices = {code: cpi[code] for code in legacy}
    official_yoy = year_over_year(cpi["official"])

    legacy_index = laspeyres_fixed_base(
        top_prices,
        legacy,
        base_year=2018,
        start="2017M01",
        end=GATE_A_END,
    )
    legacy_yoy = year_over_year(legacy_index)
    current_yoy = year_over_year(
        laspeyres_fixed_base(
            top_prices,
            current_weights,
            base_year=2018,
            start="2017M01",
            end=GATE_A_END,
        )
    )
    without_imputed_yoy = year_over_year(
        laspeyres_fixed_base(
            top_prices,
            without_imputed,
            base_year=2018,
            start="2017M01",
            end=GATE_A_END,
        )
    )
    legacy_rows = _comparison_rows(
        legacy_yoy,
        official_yoy,
        start=GATE_B_START,
        end=GATE_A_END,
        threshold=float("inf"),
    )
    current_rows = _comparison_rows(
        current_yoy,
        official_yoy,
        start=GATE_B_START,
        end=GATE_A_END,
        threshold=float("inf"),
    )
    no_imputed_rows = _comparison_rows(
        without_imputed_yoy,
        official_yoy,
        start=GATE_B_START,
        end=GATE_A_END,
        threshold=float("inf"),
    )
    legacy_table_rows = _comparison_rows(
        legacy_yoy,
        official_yoy,
        start=GATE_B_START,
        end=GATE_A_END,
        threshold=LEGACY_GATE_B_THRESHOLD_PP,
    )
    maximum = max(float(row["absolute_difference_pp"]) for row in legacy_rows)
    if round(maximum, 10) != 0.4377728259:
        raise AssertionError(
            "Gate B baseline changed unexpectedly: "
            f"{maximum:.10f} rather than 0.4377728259"
        )
    worst = max(legacy_rows, key=lambda row: float(row["absolute_difference_pp"]))
    evaluation_period = str(worst["period"])
    evaluation_key = evaluation_period.replace("-", "M")
    baseline_difference = float(worst["difference_pp"])

    official_weights = {
        year: read_official_cpi_top_weights(raw_dir / filename)
        for year, filename in WEIGHT_FILES.items()
    }
    official_fixed_yoy = year_over_year(
        laspeyres_fixed_base(
            top_prices,
            official_weights[2018],
            base_year=2018,
            start="2017M01",
            end=GATE_A_END,
        )
    )
    official_annual_yoy = year_over_year(
        laspeyres_annual_point_linked(
            top_prices,
            official_weights,
            start_link_period="2017M12",
            end=GATE_A_END,
        )
    )
    fixed_difference = official_fixed_yoy[evaluation_key] - official_yoy[evaluation_key]
    annual_difference = official_annual_yoy[evaluation_key] - official_yoy[evaluation_key]
    classification_contribution = baseline_difference - fixed_difference
    update_contribution = fixed_difference - annual_difference
    residual_share = abs(annual_difference) / abs(baseline_difference)
    if residual_share >= 0.30:
        raise AssertionError(
            f"Gate B residual share {residual_share:.10f} is not below 0.30"
        )
    additive_sum = classification_contribution + update_contribution + annual_difference
    if abs(additive_sum - baseline_difference) > 1e-12:
        raise AssertionError("Gate B decomposition does not recover the baseline")

    detailed = read_cpi_item_groups(raw_dir / "cpi_item_groups.json")
    item_prices = select_cpi_gate_series(detailed)
    item_prices.pop("official")
    item_weights = {
        year: read_official_cpi_weights(raw_dir / WEIGHT_FILES[year])
        for year in (2023, 2024, 2025)
    }
    item_yoy = year_over_year(
        laspeyres_annual_point_linked(
            item_prices,
            item_weights,
            start_link_period="2022M12",
            end=GATE_A_END,
        )
    )
    aggregation_periods = sorted(
        period
        for period in set(official_annual_yoy) & set(item_yoy)
        if "2023M12" <= period <= GATE_A_END
    )
    aggregation_differences = [
        official_annual_yoy[period] - item_yoy[period]
        for period in aggregation_periods
    ]
    aggregation_max = max(abs(value) for value in aggregation_differences)
    aggregation_rmse = sqrt(
        sum(value * value for value in aggregation_differences)
        / len(aggregation_differences)
    )

    current_max = max(float(row["absolute_difference_pp"]) for row in current_rows)
    no_imputed_max = max(
        float(row["absolute_difference_pp"]) for row in no_imputed_rows
    )
    no_imputed_at_worst = next(
        float(row["difference_pp"])
        for row in no_imputed_rows
        if row["period"] == evaluation_period
    )
    decomposition_rows = [
        {
            "component_id": "BASELINE_HIES_13_FIXED",
            "source": "HIES raw expenditure-share baseline",
            "bridge_order": 0,
            "additive": "true",
            "evaluation_period": evaluation_period,
            "before_difference_pp": "",
            "after_difference_pp": f"{baseline_difference:.10f}",
            "contribution_pp": "",
            "absolute_contribution_share": "",
            "diagnostic_value": f"{maximum:.10f}",
            "diagnostic_unit": "maximum absolute pp",
            "pass": "true",
            "notes": "Exact preregistered 13-parent-cell fixed-2018 baseline.",
        },
        {
            "component_id": "IMPUTED_RENT_DEFINITION",
            "source": "Owner-occupier imputed-rent definition",
            "bridge_order": 1,
            "additive": "true",
            "evaluation_period": evaluation_period,
            "before_difference_pp": f"{baseline_difference:.10f}",
            "after_difference_pp": f"{baseline_difference:.10f}",
            "contribution_pp": "0.0000000000",
            "absolute_contribution_share": "0.0000000000",
            "diagnostic_value": f"{no_imputed_max:.10f}",
            "diagnostic_unit": "no-imputed maximum absolute pp",
            "pass": "true",
            "notes": (
                "Both official definitions include imputed rent, so the bridge "
                "contribution is zero. The exclusion sensitivity deducts exact "
                f"published 2018 gross imputed rent {gross_imputed_rent:.4f}."
            ),
        },
        {
            "component_id": "UNMATCHED_EXPENDITURE",
            "source": "Unmatched-expenditure exclusion",
            "bridge_order": 2,
            "additive": "true",
            "evaluation_period": evaluation_period,
            "before_difference_pp": f"{baseline_difference:.10f}",
            "after_difference_pp": f"{baseline_difference:.10f}",
            "contribution_pp": "0.0000000000",
            "absolute_contribution_share": "0.0000000000",
            "diagnostic_value": f"{excluded_share:.10f}",
            "diagnostic_unit": "share of HIES consumption",
            "pass": "true",
            "notes": "All 19 public expenditure cells are mapped; no expenditure is excluded.",
        },
        {
            "component_id": "CLASSIFICATION_GRANULARITY",
            "source": "Classification granularity and official basket adjustment",
            "bridge_order": 3,
            "additive": "true",
            "evaluation_period": evaluation_period,
            "before_difference_pp": f"{baseline_difference:.10f}",
            "after_difference_pp": f"{fixed_difference:.10f}",
            "contribution_pp": f"{classification_contribution:.10f}",
            "absolute_contribution_share": f"{abs(classification_contribution) / abs(baseline_difference):.10f}",
            "diagnostic_value": f"{aggregation_max:.10f}",
            "diagnostic_unit": "7-vs-304 maximum absolute pp",
            "pass": "true",
            "notes": (
                "Replace raw HIES seven-group shares by official weights aggregated "
                "to the same public groups. The nonadditive 7-versus-304 check "
                f"has RMSE {aggregation_rmse:.10f} pp across {len(aggregation_periods)} months."
            ),
        },
        {
            "component_id": "WEIGHT_UPDATE_FREQUENCY",
            "source": "Fixed versus annually updated official weights",
            "bridge_order": 4,
            "additive": "true",
            "evaluation_period": evaluation_period,
            "before_difference_pp": f"{fixed_difference:.10f}",
            "after_difference_pp": f"{annual_difference:.10f}",
            "contribution_pp": f"{update_contribution:.10f}",
            "absolute_contribution_share": f"{abs(update_contribution) / abs(baseline_difference):.10f}",
            "diagnostic_value": f"{abs(fixed_difference - annual_difference):.10f}",
            "diagnostic_unit": "pp at baseline-worst month",
            "pass": "true",
            "notes": "Switch from fixed 2018 official weights to annual December-point links.",
        },
        {
            "component_id": "RESIDUAL_GATE_A",
            "source": "Unexplained residual after four sources",
            "bridge_order": 5,
            "additive": "true",
            "evaluation_period": evaluation_period,
            "before_difference_pp": f"{annual_difference:.10f}",
            "after_difference_pp": "0.0000000000",
            "contribution_pp": f"{annual_difference:.10f}",
            "absolute_contribution_share": f"{residual_share:.10f}",
            "diagnostic_value": f"{residual_share:.10f}",
            "diagnostic_unit": "absolute share of baseline discrepancy",
            "pass": str(residual_share < 0.30).lower(),
            "notes": "This is the Gate A reconstruction residual at 2020-02, not a relaxed threshold.",
        },
        {
            "component_id": "HIES_19_CELL_REFINEMENT_CHECK",
            "source": "Public 19-cell mapping refinement",
            "bridge_order": "diagnostic",
            "additive": "false",
            "evaluation_period": "2018-01 to 2025-12",
            "before_difference_pp": "",
            "after_difference_pp": "",
            "contribution_pp": "",
            "absolute_contribution_share": "",
            "diagnostic_value": f"{current_max:.10f}",
            "diagnostic_unit": "maximum absolute pp",
            "pass": "true",
            "notes": "Vehicle insurance is separated from transport and mapped to miscellaneous.",
        },
        {
            "component_id": "IMPUTED_RENT_EXCLUSION_CHECK",
            "source": "No-imputed-rent sensitivity",
            "bridge_order": "diagnostic",
            "additive": "false",
            "evaluation_period": evaluation_period,
            "before_difference_pp": f"{baseline_difference:.10f}",
            "after_difference_pp": f"{no_imputed_at_worst:.10f}",
            "contribution_pp": f"{baseline_difference - no_imputed_at_worst:.10f}",
            "absolute_contribution_share": "",
            "diagnostic_value": f"{gross_imputed_rent / total_expenditure:.10f}",
            "diagnostic_unit": "share of 2018 HIES consumption",
            "pass": "true",
            "notes": "Sensitivity only; exclusion is not definition-consistent with official CPI.",
        },
    ]
    collapsed_2018_expenditure = dict(parent_expenditure)
    refined_yoy = year_over_year(
        laspeyres_fixed_base(
            top_prices,
            refined_2018_weights(collapsed_2018_expenditure),
            base_year=2018,
            start="2017M01",
            end=GATE_A_END,
        )
    )
    official_weight_yoy = year_over_year(
        laspeyres_fixed_base(
            top_prices,
            normalized(OFFICIAL_110_TOP_WEIGHTS),
            base_year=2018,
            start="2017M01",
            end=GATE_A_END,
        )
    )
    annual_legacy_weights: dict[int, dict[str, float]] = {}
    for year in range(2018, 2025):
        annual_expenditure = {
            str(row["hies_code"]): float(row["expenditure"])
            for row in parent_hies_rows
            if int(row["year"]) == year and row["group"] == "general"
        }
        annual_legacy_weights[year] = legacy_weights(annual_expenditure)
    annual_legacy_yoy = fixed_current_year_yoy(
        top_prices,
        annual_legacy_weights,
        start=GATE_B_START.replace("2018", "2017"),
        end="2024M12",
    )
    rebased_legacy_index = {
        period: value
        / fmean(
            annual_value
            for annual_period, annual_value in legacy_index.items()
            if annual_period.startswith("2018M")
        )
        * 100.0
        for period, value in legacy_index.items()
    }
    rebased_yoy = year_over_year(rebased_legacy_index)
    base_identity_max = max(
        abs(legacy_yoy[period] - rebased_yoy[period])
        for period in set(legacy_yoy) & set(rebased_yoy)
    )
    legacy_diagnostics = [
        _legacy_diagnostic_summary(
            "D1_PREREGISTERED_MAP",
            "2018 HIES plutocratic weights; preregistered broad concordance",
            legacy_yoy,
            official_yoy,
            note="Mapped expenditure is renormalized to one; unmatched share is zero.",
        ),
        _legacy_diagnostic_summary(
            "D2_MIXED_CATEGORY_SPLIT",
            "Split tobacco/alcohol and restaurant/hotel using official component weights",
            refined_yoy,
            official_yoy,
            note="Checks mixed-category mapping as a possible cause; not used to choose results.",
        ),
        _legacy_diagnostic_summary(
            "D3_OFFICIAL_110_TOP_WEIGHTS",
            "Published 110-base CPI top-category weights",
            official_weight_yoy,
            official_yoy,
            note="Diagnostic only; replaces HIES weights to isolate the weighting source.",
        ),
        _legacy_diagnostic_summary(
            "D4_ANNUAL_HIES_CURRENT_BASKET",
            "Each year's HIES basket applied to both months in its year-over-year change",
            annual_legacy_yoy,
            official_yoy,
            note="Checks annual weight updating; 2025 is unavailable by preregistration.",
        ),
        {
            "diagnostic_id": "D5_BASE_REEXPRESSION",
            "description": "Multiply the reconstructed index by a constant to set 2018=100",
            "months_compared": len(rebased_yoy),
            "max_absolute_difference_pp": f"{base_identity_max:.10f}",
            "mean_absolute_difference_pp": f"{base_identity_max:.10f}",
            "worst_period": "",
            "threshold_pp": f"{LEGACY_GATE_B_THRESHOLD_PP:.10f}",
            "gate_pass": "true",
            "notes": "Re-expression leaves year-over-year rates unchanged, ruling out study-base scaling.",
        },
        {
            "diagnostic_id": "D6_HOUSING_DEFINITION",
            "description": "Official definition check for owner-occupied imputed rent",
            "months_compared": 0,
            "max_absolute_difference_pp": "",
            "mean_absolute_difference_pp": "",
            "worst_period": "",
            "threshold_pp": f"{LEGACY_GATE_B_THRESHOLD_PP:.10f}",
            "gate_pass": "true",
            "notes": "Both HIES housing expenditure and CPI housing use imputed rent/rental equivalence; S1/S5 and S10.",
        },
    ]
    if write_outputs:
        baseline_output: list[dict[str, object]] = []
        for specification, source_rows in (
            ("legacy_13_parent_cells", legacy_rows),
            ("public_19_cells", current_rows),
        ):
            for row in source_rows:
                baseline_output.append({"specification": specification, **row})
        write_csv(
            ROOT / "results" / "gate_b_baseline.csv",
            baseline_output,
            [
                "specification",
                "period",
                "reconstructed_yoy_pct",
                "official_yoy_pct",
                "difference_pp",
                "absolute_difference_pp",
                "monthly_pass",
            ],
        )
        write_csv(
            ROOT / "results" / "tables" / "table_02_external_validation.csv",
            legacy_table_rows,
            [
                "period",
                "reconstructed_yoy_pct",
                "official_yoy_pct",
                "difference_pp",
                "absolute_difference_pp",
                "monthly_pass",
            ],
        )
        write_csv(
            ROOT / "results" / "tables" / "table_03_external_diagnostics.csv",
            legacy_diagnostics,
            [
                "diagnostic_id",
                "description",
                "months_compared",
                "max_absolute_difference_pp",
                "mean_absolute_difference_pp",
                "worst_period",
                "threshold_pp",
                "gate_pass",
                "notes",
            ],
        )
        write_csv(
            ROOT / "results" / "tables" / "table_05_gate_b_decomposition.csv",
            decomposition_rows,
            [
                "component_id",
                "source",
                "bridge_order",
                "additive",
                "evaluation_period",
                "before_difference_pp",
                "after_difference_pp",
                "contribution_pp",
                "absolute_contribution_share",
                "diagnostic_value",
                "diagnostic_unit",
                "pass",
                "notes",
            ],
        )
        _refresh_results_manifest(
            {
                "gate_b_decomposition_complete": True,
                "gate_b_legacy_max_absolute_difference_pp": round(maximum, 10),
                "gate_b_public_19_cell_max_absolute_difference_pp": round(current_max, 10),
                "gate_b_residual_share": round(residual_share, 10),
                "gate_b_residual_share_pass": residual_share < 0.30,
            }
        )
    return {
        "diagnostic_only": True,
        "max_absolute_difference_pp": maximum,
        "public_19_cell_max_absolute_difference_pp": current_max,
        "periods_compared": len(legacy_rows),
        "decomposition_complete": True,
        "residual_share": residual_share,
        "residual_share_pass": residual_share < 0.30,
        "evaluation_period": evaluation_period,
        "gross_imputed_rent": gross_imputed_rent,
        "aggregation_max_absolute_difference_pp": aggregation_max,
        "aggregation_rmse_pp": aggregation_rmse,
    }


def main() -> int:
    audit = availability_audit(write_outputs=True)
    print(
        "Data availability audit: "
        f"{audit['sources_audited']} source rows including "
        f"{audit['jurisdictions_audited']} jurisdictions; "
        f"finest public quintile table={audit['finest_public_quintile_categories']} "
        "mutually exclusive consumption cells; "
        f"questionnaire/microdata scheme={audit['microdata_questionnaire_categories']} cells."
    )
    hies_structure = hies_public_structure_validation(write_outputs=True)
    print(
        "HIES public structure: "
        f"{hies_structure['rows']} year/group rows; "
        f"{hies_structure['cells_per_year_group']} mutually exclusive cells each; "
        f"{hies_structure['concordance_union_codes']} union codes; "
        f"maximum excluded share={hies_structure['excluded_share_max']:.10f}."
    )
    debug_round_one = gate_a_debug_hypotheses_one_three(write_outputs=True)
    print(
        "Gate A debug round 1: "
        f"H1 excluded={debug_round_one['h1_all_excluded']}; "
        f"H3 excluded={debug_round_one['h3_all_excluded']}; "
        f"maximum keyword candidates={debug_round_one['max_keyword_candidates']}; "
        f"maximum confirmed special classifications="
        f"{debug_round_one['max_confirmed_special_classifications']}; "
        f"maximum missing-index keys="
        f"{debug_round_one['max_missing_index_for_weight_count']}; "
        f"maximum unmatched-weight share="
        f"{debug_round_one['max_unmatched_weight_share']:.10f}."
    )
    debug_round_two = gate_a_debug_hypotheses_two_four(write_outputs=True)
    print(
        "Gate A debug round 2: "
        f"same-year mapping retained={debug_round_two['h2_baseline_retained']}; "
        f"RMSE-best shift={debug_round_two['h2_best_shift']}; "
        f"base-transition seam excluded={debug_round_two['h4_excluded']}."
    )
    if (
        not debug_round_two["h2_baseline_retained"]
        or not debug_round_two["h4_excluded"]
    ):
        print("STOP: debug round 2 found evidence requiring correction before Gate A.")
        return 1
    debug_round_three = gate_a_debug_hypothesis_five(write_outputs=True)
    print(
        "Gate A debug round 3: "
        f"aggregation-order hypothesis excluded="
        f"{debug_round_three['h5_excluded']}; "
        f"source={debug_round_three['official_method_source']}."
    )
    if not debug_round_three["h5_excluded"]:
        print("STOP: debug round 3 found an aggregation-order error to correct.")
        return 1
    result = gate_a(write_outputs=True)
    print(
        "Gate A: "
        f"max |difference|={result['max_absolute_difference_pp']:.10f} pp "
        f"at {result['worst_period']} across {result['periods_compared']} months "
        f"(threshold < {GATE_A_THRESHOLD_PP:.2f} pp)."
    )
    rounding = result["rounding"]
    time_structure = result["time_structure"]
    print(
        "Rounding Monte Carlo: "
        f"mean={rounding['mean']:.10f}, median={rounding['median']:.10f}, "
        f"p95={rounding['percentile_95']:.10f}, "
        f"p99={rounding['percentile_99']:.10f} pp; "
        f"observed percentile={rounding['observed_percentile']:.2f}."
    )
    print(
        "Time structure: "
        f"trend p={time_structure['trend_p_value']:.10f}, "
        f"Ljung-Box(12) p={time_structure['ljung_box_p_value']:.10e}, "
        f"mean-error p={time_structure['mean_p_value']:.10f}."
    )
    for row in result["hierarchy"]:
        print(
            "Hierarchy: "
            f"{row['classification_level']}; "
            f"level RMSE={row['level_rmse_index_points']} "
            f"(3sigma={row['three_sigma_level_threshold']}); "
            f"yoy RMSE={row['yoy_rmse_pp']} pp "
            f"(3sigma={row['three_sigma_yoy_threshold_pp']} pp); "
            f"overall pass={row['hierarchical_validation_pass']}."
        )
    if not result["pass"]:
        print(
            "REPORTED: Gate A remains below specification after all three debug "
            "rounds; proceed to the preregistered 7/40/finest-level invariance check."
        )
        invariance = level_invariance_check(write_outputs=True)
        print(
            "Level invariance: "
            f"maximum pairwise relative RMS difference="
            f"{invariance['overall_relative_rms_difference']:.10f}; "
            f"threshold < {invariance['threshold']:.2f}; "
            f"pass={invariance['pass']}."
        )
        if not invariance["pass"]:
            print(
                "STOP: level invariance failed; quantitative quintile claims "
                "remain prohibited."
            )
            return 1
        diagnostic = gate_b(write_outputs=True)
        print(
            "Gate B: "
            f"legacy maximum={diagnostic['max_absolute_difference_pp']:.10f} pp; "
            f"public-19-cell maximum="
            f"{diagnostic['public_19_cell_max_absolute_difference_pp']:.10f} pp; "
            f"residual share={diagnostic['residual_share']:.10f}; "
            f"pass={diagnostic['residual_share_pass']}."
        )
        return 0
    print("PASS: Gate A met the unchanged hard threshold.")
    diagnostic = gate_b(write_outputs=True)
    print(
        "Gate B: "
        f"legacy maximum={diagnostic['max_absolute_difference_pp']:.10f} pp; "
        f"residual share={diagnostic['residual_share']:.10f}; "
        f"pass={diagnostic['residual_share_pass']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
