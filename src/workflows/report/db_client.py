"""錯題病歷庫：以 Python 內建 sqlite3 儲存學生的錯題紀錄。

預設資料庫位於專案根目錄的 `data/mathmind_mistakes.db`（已列入 .gitignore）；
測試時可傳入自訂 `db_path` 以隔離資料。
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "mathmind_mistakes.db"

_COLUMNS = ("created_at", "question_text", "draft_latex", "error_type", "strategy_used", "concept_category")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class MistakeRecord(BaseModel):
    """單筆錯題病歷資料模型。"""

    id: int | None = Field(default=None, description="資料庫自動遞增主鍵")
    created_at: str = Field(default_factory=_utc_now, description="歸檔時間 (UTC)")
    question_text: str = Field(description="題目文字或 OCR 辨識結果")
    draft_latex: str = Field(default="", description="學生草稿算式")
    error_type: str = Field(description="4 大錯因標籤（計算錯誤/繞遠路/少用條件/方向錯誤）")
    strategy_used: str = Field(description="3 大思考切入點（從目標出發/從條件出發/從定義出發）")
    concept_category: str = Field(default="綜合單元", description="數學單元分類（如：微積分、二次曲線、空間向量）")


class MistakeDBClient:
    """SQLite 錯題病歷庫讀寫客戶端。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """開啟連線，成功時 commit、失敗時 rollback，最後一律關閉。

        注意：`with sqlite3.connect(...)` 只會 commit／rollback 而不會關閉連線，
        在 Windows 上會持續鎖住資料庫檔案。
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS mistake_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    question_text TEXT NOT NULL,
                    draft_latex TEXT NOT NULL DEFAULT '',
                    error_type TEXT NOT NULL,
                    strategy_used TEXT NOT NULL,
                    concept_category TEXT NOT NULL DEFAULT '綜合單元'
                )
                """
            )

    def add_record(self, record: MistakeRecord) -> MistakeRecord:
        """寫入一筆錯題病歷，回傳含 id 的新物件（不修改傳入的 record）。"""
        with self._connect() as conn:
            cursor = conn.execute(
                f"INSERT INTO mistake_records ({', '.join(_COLUMNS)}) VALUES ({', '.join('?' * len(_COLUMNS))})",
                tuple(getattr(record, column) for column in _COLUMNS),
            )
            record_id = cursor.lastrowid
        return record.model_copy(update={"id": record_id})

    def list_records(self, limit: int | None = 100) -> list[MistakeRecord]:
        """依歸檔順序由新到舊查詢錯題病歷；`limit=None` 時回傳全部。"""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT id, {', '.join(_COLUMNS)} FROM mistake_records ORDER BY id DESC LIMIT ?",
                (-1 if limit is None else limit,),  # SQLite：LIMIT -1 表示不限筆數
            ).fetchall()
        return [MistakeRecord(**dict(row)) for row in rows]

    def count_records(self) -> int:
        """取得病歷庫總題數。"""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM mistake_records").fetchone()
        return int(row["cnt"])
