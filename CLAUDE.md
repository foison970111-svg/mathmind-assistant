# MathMind Assistant

高中數學 AI 家教 Agent。採用**蘇格拉底式提問**引導學生思考，**不直接給答案**。

學生上傳題目與手寫草稿後，系統會：
1. **診斷卡點**：計算錯誤、繞遠路、少用條件、方向錯誤。
2. **提供思考切入點**：從目標出發、從條件出發、從定義出發。
3. **防劇透 Guardrail**：絕不輸出最終答案或最終數值。

## 開發指令

```bash
pip install -r requirements.txt   # 安裝依賴
streamlit run app.py              # 啟動前端
pytest                            # 執行測試
```

## 專案結構

```
app.py                      # Streamlit 前端
config/                     # 設定檔（模型、prompt 等）
docs/                       # 文件
src/core/                   # 核心元件：OCR、意圖分流
  ocr_engine.py             #   OCREngine → OCRResult
  intent_router.py          #   IntentRouter → RouterDecision
src/workflows/diagnosis/    # 卡點診斷流程（有草稿時）
src/workflows/concept_rag/  # 觀念檢索問答
src/workflows/report/       # 學習報告
src/database/               # 資料存取
tests/                      # pytest 測試
```

## 開發規範

- **Python 3.10+**，可使用 `X | None`、`match` 等語法。
- 所有函式必須有 **Type Hints**；跨模組傳遞的資料結構一律使用 **Pydantic `BaseModel`**。
- 數學公式使用 **LaTeX**：行內 `$...$`，獨立區塊 `$$...$$`（Streamlit markdown 可直接渲染）。
- **防劇透原則**（最高優先）：
  - 任何面向學生的輸出都不得包含最終答案或最終數值。
  - 以提問、提示、指出卡點類型取代直接解題。
  - 新增 workflow 時，輸出必須經過 Guardrail 檢查。
- 外部服務（LLM、OCR）先以 Mock 實作，API 金鑰透過 `.env` + `python-dotenv` 載入，不得寫死在程式碼中。
