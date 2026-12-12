"""錯題病歷庫與學生人物畫像：本地 SQLite／Turso 雲端 SQLite（HTTP Pipeline API）雙模式。

連線選擇（由上而下）：
1. 呼叫端明確傳入 `db_path`（例如 pytest 的 `tmp_path`）：一律使用本地 `sqlite3`，絕不連線雲端。
2. 參數或環境變數／`st.secrets` 同時提供 `TURSO_DATABASE_URL` 與 `TURSO_AUTH_TOKEN`：
   以標準庫 `urllib.request` 呼叫 Turso 的 `/v2/pipeline` HTTP API（不需編譯 libsql 套件）。
3. 其餘情況退回本地 `data/mathmind_mistakes.db`（已列入 .gitignore）。
"""

from __future__ import annotations

import base64
import json
import logging
import sqlite3
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from src.core.llm_client import get_api_key

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "mathmind_mistakes.db"
DEFAULT_USER_ID = "guest"
TURSO_URL_ENV = "TURSO_DATABASE_URL"
TURSO_TOKEN_ENV = "TURSO_AUTH_TOKEN"
TURSO_TIMEOUT_SECONDS = 10.0

_COLUMNS = ("created_at", "question_text", "draft_latex", "error_type", "strategy_used", "concept_category", "user_id")
_PERSONA_COLUMNS = (
    "user_id",
    "learner_archetype",
    "weak_units",
    "common_error_patterns",
    "preferred_guidance_style",
    "tutor_instruction",
    "interaction_count",
    "session_summary",
    "created_at",
    "updated_at",
)
_PERSONA_JSON_COLUMNS = ("weak_units", "common_error_patterns")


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
    user_id: str = Field(default=DEFAULT_USER_ID, description="學習者暱稱（未設定時為 guest）")


class StudentPersona(BaseModel):
    """由錯題統計與對話互動動態演化的學生人物畫像（不含任何目標校系、分數或問卷欄位）。"""

    user_id: str = Field(description="學習者暱稱")
    learner_archetype: str = Field(default="", description="學習者類型標籤，如「粗心計算型」")
    weak_units: list[str] = Field(default_factory=list, description="錯題最集中的單元（由多到少）")
    common_error_patterns: list[str] = Field(default_factory=list, description="常見錯因模式摘要")
    preferred_guidance_style: str = Field(default="", description="從對話互動萃取的引導偏好")
    tutor_instruction: str = Field(default="", description="給 AI 家教的簡短教學調整指令")
    interaction_count: int = Field(default=0, description="畫像累計更新次數")
    session_summary: str = Field(default="", description="跨次滾動式學習摘要（150 字以內，不含最終答案）")
    created_at: str = Field(default_factory=_utc_now, description="建立時間 (UTC)")
    updated_at: str = Field(default_factory=_utc_now, description="最後更新時間 (UTC)")


# ---------- Turso HTTP Pipeline API 輕量連線（相容 sqlite3 的 execute / fetchall / fetchone） ----------


class TursoError(RuntimeError):
    """Turso HTTP API 回傳錯誤或無法連線。"""


class TursoRow:
    """模擬 `sqlite3.Row`：可用欄位名稱或索引取值，也可 `dict(row)`。"""

    def __init__(self, columns: Sequence[str], values: Sequence[Any]) -> None:
        self._columns = list(columns)
        self._values = list(values)

    def keys(self) -> list[str]:
        return list(self._columns)

    def __getitem__(self, key: int | str) -> Any:
        if isinstance(key, int):
            return self._values[key]
        return self._values[self._columns.index(key)]

    def __len__(self) -> int:
        return len(self._values)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._values)


class TursoCursor:
    """單次 SQL 執行結果。"""

    def __init__(self, rows: list[TursoRow], lastrowid: int | None, rowcount: int) -> None:
        self._rows = rows
        self._position = 0
        self.lastrowid = lastrowid
        self.rowcount = rowcount

    def fetchall(self) -> list[TursoRow]:
        rows = self._rows[self._position :]
        self._position = len(self._rows)
        return rows

    def fetchone(self) -> TursoRow | None:
        if self._position >= len(self._rows):
            return None
        row = self._rows[self._position]
        self._position += 1
        return row


class _Response(Protocol):
    def read(self) -> bytes: ...

    def __enter__(self) -> _Response: ...

    def __exit__(self, *args: object) -> object: ...


Opener = Callable[..., _Response]


def turso_http_base_url(database_url: str) -> str:
    """`libsql://xxx.turso.io` → `https://xxx.turso.io`（去掉結尾斜線）。"""
    url = database_url.strip()
    if url.startswith("libsql://"):
        url = "https://" + url[len("libsql://") :]
    return url.rstrip("/")


def _encode_arg(value: Any) -> dict[str, Any]:
    """Python 值 → Hrana 參數格式（整數以字串傳遞，避免 JSON 精度問題）。"""
    if value is None:
        return {"type": "null"}
    if isinstance(value, bool):
        return {"type": "integer", "value": str(int(value))}
    if isinstance(value, int):
        return {"type": "integer", "value": str(value)}
    if isinstance(value, float):
        return {"type": "float", "value": value}
    if isinstance(value, bytes):
        return {"type": "blob", "base64": base64.b64encode(value).decode("ascii")}
    return {"type": "text", "value": str(value)}


def _decode_value(cell: dict[str, Any]) -> Any:
    kind = cell.get("type")
    if kind == "null":
        return None
    if kind == "integer":
        return int(cell["value"])
    if kind == "float":
        return float(cell["value"])
    if kind == "blob":
        return base64.b64decode(cell.get("base64", ""))
    return cell.get("value")


class TursoHTTPConnection:
    """以 Turso `/v2/pipeline` HTTP API 執行 SQL 的輕量連線包裝器。

    每次 `execute()` 是一個獨立請求（自動 commit），因此 `commit()`／`rollback()` 為 no-op。
    `opener` 預設為 `urllib.request.urlopen`，測試可注入假的 opener 攔截請求。
    """

    def __init__(
        self,
        database_url: str,
        auth_token: str,
        *,
        timeout: float = TURSO_TIMEOUT_SECONDS,
        opener: Opener | None = None,
    ) -> None:
        self.base_url = turso_http_base_url(database_url)
        self.pipeline_url = f"{self.base_url}/v2/pipeline"
        self._auth_token = auth_token
        self._timeout = timeout
        self._opener = opener or urllib.request.urlopen
        self.row_factory: object = None  # 相容 sqlite3.Connection 介面；列一律為 TursoRow

    def execute(self, sql: str, params: Sequence[Any] = ()) -> TursoCursor:
        payload = {
            "requests": [
                {"type": "execute", "stmt": {"sql": sql, "args": [_encode_arg(p) for p in params]}},
                {"type": "close"},
            ]
        }
        request = urllib.request.Request(
            self.pipeline_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {self._auth_token}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener(request, timeout=self._timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise TursoError(f"Turso HTTP {exc.code}：{exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TursoError(f"無法連線 Turso：{exc}") from exc
        except json.JSONDecodeError as exc:
            raise TursoError("Turso 回應不是有效的 JSON") from exc
        return self._parse_result(body)

    @staticmethod
    def _parse_result(body: dict[str, Any]) -> TursoCursor:
        results = body.get("results") or []
        if not results:
            raise TursoError("Turso 回應缺少 results")
        first = results[0]
        if first.get("type") != "ok":
            message = (first.get("error") or {}).get("message", "未知錯誤")
            raise TursoError(f"Turso SQL 執行失敗：{message}")
        result = first.get("response", {}).get("result", {})
        columns = [col.get("name") or "" for col in result.get("cols", [])]
        rows = [TursoRow(columns, [_decode_value(cell) for cell in row]) for row in result.get("rows", [])]
        last_id = result.get("last_insert_rowid")
        return TursoCursor(
            rows=rows,
            lastrowid=int(last_id) if last_id not in (None, "") else None,
            rowcount=int(result.get("affected_row_count") or 0),
        )

    def commit(self) -> None:
        """每個 HTTP 請求皆自動 commit。"""

    def rollback(self) -> None:
        """HTTP 模式無跨請求交易，無需 rollback。"""

    def close(self) -> None:
        """無持久連線需要關閉。"""


# ---------- 病歷庫客戶端 ----------


class MistakeDBClient:
    """錯題病歷庫與學生人物畫像的讀寫客戶端（本地 SQLite 或 Turso 雲端）。"""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        turso_url: str | None = None,
        turso_token: str | None = None,
        opener: Opener | None = None,
    ) -> None:
        self._turso: tuple[str, str] | None = None
        self._opener = opener
        if db_path is not None:
            # 測試隔離優先：明確指定本地路徑時絕不連線雲端
            self.db_path: Path | None = Path(db_path)
        else:
            url = turso_url or get_api_key(TURSO_URL_ENV)
            token = turso_token or get_api_key(TURSO_TOKEN_ENV)
            if url and token:
                self._turso = (url, token)
                self.db_path = None
            else:
                self.db_path = DEFAULT_DB_PATH
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @property
    def is_remote(self) -> bool:
        """是否連線 Turso 雲端資料庫。"""
        return self._turso is not None

    @property
    def backend_label(self) -> str:
        return "Turso 雲端" if self.is_remote else "本地 SQLite"

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        """開啟連線，成功時 commit、失敗時 rollback，最後一律關閉。

        注意：`with sqlite3.connect(...)` 只會 commit／rollback 而不會關閉連線，
        在 Windows 上會持續鎖住資料庫檔案。
        """
        conn: Any
        if self._turso is not None:
            conn = TursoHTTPConnection(self._turso[0], self._turso[1], opener=self._opener)
        else:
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
                    concept_category TEXT NOT NULL DEFAULT '綜合單元',
                    user_id TEXT NOT NULL DEFAULT 'guest'
                )
                """
            )
            # 舊版資料表沒有 user_id：安全補上欄位，既有紀錄自動歸屬 guest
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(mistake_records)").fetchall()}
            if "user_id" not in columns:
                conn.execute("ALTER TABLE mistake_records ADD COLUMN user_id TEXT NOT NULL DEFAULT 'guest'")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_mistake_records_user ON mistake_records (user_id)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS student_persona (
                    user_id TEXT PRIMARY KEY,
                    learner_archetype TEXT NOT NULL DEFAULT '',
                    weak_units TEXT NOT NULL DEFAULT '[]',
                    common_error_patterns TEXT NOT NULL DEFAULT '[]',
                    preferred_guidance_style TEXT NOT NULL DEFAULT '',
                    tutor_instruction TEXT NOT NULL DEFAULT '',
                    interaction_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    session_summary TEXT NOT NULL DEFAULT ''
                )
                """
            )
            # 舊版畫像表沒有 session_summary：安全補上欄位，既有畫像保留、摘要預設為空字串
            persona_columns = {row["name"] for row in conn.execute("PRAGMA table_info(student_persona)").fetchall()}
            if "session_summary" not in persona_columns:
                conn.execute("ALTER TABLE student_persona ADD COLUMN session_summary TEXT NOT NULL DEFAULT ''")

    # ----- 錯題紀錄 -----

    def add_record(self, record: MistakeRecord) -> MistakeRecord:
        """寫入一筆錯題病歷，回傳含 id 的新物件（不修改傳入的 record）。"""
        with self._connect() as conn:
            cursor = conn.execute(
                f"INSERT INTO mistake_records ({', '.join(_COLUMNS)}) VALUES ({', '.join('?' * len(_COLUMNS))})",
                tuple(getattr(record, column) for column in _COLUMNS),
            )
            record_id = cursor.lastrowid
        return record.model_copy(update={"id": record_id})

    def list_records(self, limit: int | None = 100, user_id: str | None = None) -> list[MistakeRecord]:
        """依歸檔順序由新到舊查詢錯題病歷；`limit=None` 時回傳全部，`user_id=None` 時不過濾使用者。"""
        where, params = _user_filter(user_id)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT id, {', '.join(_COLUMNS)} FROM mistake_records{where} ORDER BY id DESC LIMIT ?",
                (*params, -1 if limit is None else limit),  # SQLite：LIMIT -1 表示不限筆數
            ).fetchall()
        return [MistakeRecord(**dict(row)) for row in rows]

    def count_records(self, user_id: str | None = None) -> int:
        """取得病歷庫總題數；指定 `user_id` 時只計算該學習者。"""
        where, params = _user_filter(user_id)
        with self._connect() as conn:
            row = conn.execute(f"SELECT COUNT(*) AS cnt FROM mistake_records{where}", params).fetchone()
        return int(row["cnt"])

    # ----- 學生人物畫像 -----

    def get_persona(self, user_id: str) -> StudentPersona | None:
        """讀取學習者的人物畫像；尚未建立時回傳 None。"""
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {', '.join(_PERSONA_COLUMNS)} FROM student_persona WHERE user_id = ?", (user_id,)
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        for column in _PERSONA_JSON_COLUMNS:
            data[column] = _load_json_list(data.get(column))
        return StudentPersona(**data)

    def upsert_persona(self, persona: StudentPersona) -> StudentPersona:
        """新增或更新人物畫像；更新時保留原本的 created_at，updated_at 改為現在。"""
        saved = persona.model_copy(update={"updated_at": _utc_now()})
        values = [
            json.dumps(getattr(saved, column), ensure_ascii=False)
            if column in _PERSONA_JSON_COLUMNS
            else getattr(saved, column)
            for column in _PERSONA_COLUMNS
        ]
        updates = ", ".join(f"{c} = excluded.{c}" for c in _PERSONA_COLUMNS if c not in ("user_id", "created_at"))
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO student_persona ({', '.join(_PERSONA_COLUMNS)}) "
                f"VALUES ({', '.join('?' * len(_PERSONA_COLUMNS))}) "
                f"ON CONFLICT(user_id) DO UPDATE SET {updates}",
                values,
            )
        return self.get_persona(saved.user_id) or saved

    def user_exists(self, user_id: str) -> bool:
        """該暱稱是否已有錯題或人物畫像紀錄（供前端做重複暱稱提醒）。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT EXISTS(SELECT 1 FROM mistake_records WHERE user_id = ?) "
                "OR EXISTS(SELECT 1 FROM student_persona WHERE user_id = ?) AS found",
                (user_id, user_id),
            ).fetchone()
        return bool(row["found"])


def _user_filter(user_id: str | None) -> tuple[str, tuple[Any, ...]]:
    if user_id is None:
        return "", ()
    return " WHERE user_id = ?", (user_id,)


def _load_json_list(raw: object) -> list[str]:
    if not raw:
        return []
    try:
        value = json.loads(str(raw))
    except json.JSONDecodeError:
        logger.warning("人物畫像欄位不是有效的 JSON，改視為空清單：%r", raw)
        return []
    return [str(item) for item in value] if isinstance(value, list) else []
