# 臺灣所得分位通膨差異

這個 repository 是論文〈臺灣所得分位通膨差異與公開資料可重建性的階層稽核：2018--2024 年的年度連鎖指數證據〉的完整可重現包。作者為楊世永。

研究使用行政院主計總處的家庭收支調查公開表、CPI 基本分類指數與官方權數，建立所得五等分位年度連鎖通膨指數。所有原始來源、取得日、位元組與 SHA-256 均登錄在 `data/source_manifest.csv`；原始檔不納入版本控制，重現程式會在缺檔時依 manifest 下載並驗證。

## 核心結果

- Gate A 的 0.02 個百分點硬門檻未放寬。三輪除錯排除五個實作假說後，七大類重建的最大年增率絕對差為 0.0453475118 個百分點，故論文明確記為未通過。
- 7、40、304 層級的 Q1--Q5 差距最大相對 RMS 差為 0.0964854802，通過事前 20% 的差異不變性條件。
- 2018--2024 年 Q1--Q5 平均差距為 0.0546467252 個百分點，年別權數拔靴 95% 區間為 [0.0349472826, 0.0785707723]，累積差距為 0.6326109540 個百分點。
- 2024 年 Q1 平均通膨率為 2.5840799058%，Q5 為 2.4331148649%，差距為 0.1509650409 個百分點；年別拔靴 95% 區間為 [0.1221296900, 0.2436448930]。
- 2024 年 12 月 Q1--Q5 差距為 0.2390844161 個百分點，族 A Holm 校正後拔靴 p 值為 0.0167983202。
- 事後年化線性趨勢為 0.0151296429 個百分點，12 個月區塊拔靴區間跨零；80% power 的方向中立 MDE 為 0.0592198165 個百分點／年，因此結論是「未檢出趨勢」，不是「趨勢不存在」。

這些結果支持在明示水準重建限制下報告分位差距；不支持把公開粗分類權數視為官方 CPI 權數的替代品。

## 一鍵重現

建議使用 Python 3.12，並安裝 Tectonic 或可用的 XeLaTeX：

```text
python -m pip install -r requirements-repro.txt
python scripts/reproduce_all.py
```

單一入口會依序：

1. 清空 `results/tables/` 與 `results/figures/`。
2. 下載缺少的官方原始檔並核對 SHA-256。
3. 執行 Gate A、Gate B、三輪除錯結果與資料可得性稽核。
4. 重建分位指數、誤差傳遞、分解與全部敏感度分析。
5. 產生所有 CSV 與 PDF 圖。
6. 驗證論文 19 個表號與 19 份 CSV 的雙向一對一，並反查每個標記數字。
7. 編譯 `paper/inflation_inequality_tw.pdf`、修正 ToUnicode，檢查缺字、溢出行與 LaTeX 錯誤。

網路下載只在原始資料或版式字型缺少時發生。若官方檔案已變更，SHA-256 不符會立即停止，不會靜默接受新內容。

## 個別驗證

```text
python scripts/verify_external.py
python scripts/verify_paper_numbers.py --pdf paper/inflation_inequality_tw.pdf --log paper/build/main.log
python -m pytest -q
```

`verify_external.py` 保持單一檔案，內含 `gate_a()` 與 `gate_b()`。固定基期與年度連鎖指數都在 `src/inflation_tw/index.py`，函式名稱分別為 `laspeyres_fixed_base()` 與 `laspeyres_annual_chained()`。

## 研究邊界

- HIES 全國年報的免申請公開五等分位表可用到 19 個消費細胞。
- 52 類原始資料存在但須申請、審核、簽保密切結並可能收費；本文為確保第三方可重現，未使用申請資料。
- `PREANALYSIS.md` 原內容不改寫，所有規格變更只附加在檔尾修訂紀錄；年度連鎖與 Gate A 定位修訂均早於任何分位結果，完整期間、趨勢、MDE 與權數比較則明列為事後分析。
- 原始資料的權利仍屬各發布機關，本 repository 不重新授權第三方資料。

## 主要產出

- 論文：`paper/inflation_inequality_tw.pdf`
- 預分析計畫：`PREANALYSIS.md`
- 資料來源：`data/source_manifest.csv`
- 分類對應：`config/concordance_hies_cpi.csv`
- 論文表：`results/tables/`
- 論文圖：`results/figures/`

## 授權與 AI 使用

程式碼採 MIT License；作者原創的論文與說明文件採 CC BY 4.0。官方資料不包含在這些授權內。AI 協作範圍與人工責任界線見 `AI_USE.md`。
