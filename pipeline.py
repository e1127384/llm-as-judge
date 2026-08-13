import asyncio
import base64
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiosqlite
import httpx
import yaml

# =====================================================================
# 1. CONFIGURATION & LOGGING SETUP
# =====================================================================
CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_config(path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Load and return the YAML configuration file."""
    with path.open() as fh:
        return yaml.safe_load(fh)


CFG = load_config()

# Resolved top-level settings
DB_PATH: str = CFG["db_path"]
GRAPHQL_ENDPOINT: str = CFG["endpoints"]["graphql"]
DATABRICKS_ENDPOINT: str = CFG["endpoints"]["databricks"]
GEMMA_LOCAL_ENDPOINT: str = CFG["endpoints"]["gemma_local"]
FAITH_AUTH_ENDPOINT: str = CFG["endpoints"]["faith_auth"]

FAITH_CLIENT_ID: str = CFG["auth"]["faith"]["client_id"]
FAITH_CLIENT_SECRET: str = CFG["auth"]["faith"]["client_secret"]
OIDC_JAR_PATH: str = CFG["auth"]["databricks_oidc"]["jar_path"]
OIDC_KEYSTORE: str = CFG["auth"]["databricks_oidc"]["keystore"]
TOKEN_REFRESH_BUFFER: int = CFG["auth"]["token_refresh_buffer_seconds"]

MAX_CONCURRENT_CASES: int = CFG["concurrency"]["max_concurrent_cases"]

SUM_TEMPERATURE: float = CFG["summarisation"]["temperature"]
SUM_MAX_TOKENS: int = CFG["summarisation"]["max_tokens"]
SUM_TIMEOUT: float = CFG["summarisation"]["http_timeout_seconds"]
SUM_CONNECT_TIMEOUT: float = CFG["summarisation"]["http_connect_timeout_seconds"]
SUM_MAX_RETRIES: int = CFG["summarisation"]["max_retries"]
SUM_INITIAL_BACKOFF: float = CFG["summarisation"]["initial_backoff_seconds"]

EVAL_MODEL: str = CFG["evaluation"]["model"]
EVAL_TEMPERATURE: float = CFG["evaluation"]["temperature"]
EVAL_TIMEOUT: float = CFG["evaluation"]["http_timeout_seconds"]

QWEN_INLINE_SYSTEM_PROMPT: str = CFG["prompts"]["qwen_inline_system"].strip()
QWEN_DETAILED_SYSTEM_PROMPT: str = CFG["prompts"]["qwen_detailed_system"].strip()
GEMMA_EVAL_PROMPT: str = CFG["prompts"]["gemma_eval"].strip()

_log_cfg = CFG.get("logging", {})
logging.basicConfig(
    level=getattr(logging, _log_cfg.get("level", "INFO").upper(), logging.INFO),
    format=_log_cfg.get("format", "%(asctime)s [%(levelname)s] %(message)s"),
    datefmt=_log_cfg.get("datefmt", "%Y-%m-%d %H:%M:%S"),
)


def resolve_case_ids() -> List[str]:
    """Build the list of case IDs from the config (explicit list or range)."""
    cases_cfg = CFG.get("cases", {})
    if "ids" in cases_cfg and cases_cfg["ids"]:
        return [str(cid) for cid in cases_cfg["ids"]]
    r = cases_cfg.get("range", {})
    prefix = r.get("prefix", "CASE_")
    start = int(r.get("start", 1))
    end = int(r.get("end", 20))
    return [f"{prefix}{i}" for i in range(start, end + 1)]


# =====================================================================
# 2. SQLITE SCHEMA DEFINITION
# =====================================================================
SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    status TEXT CHECK(status IN ('PENDING', 'FETCHED', 'SUMMARIZED', 'COMPLETED', 'FAILED')) NOT NULL DEFAULT 'PENDING',
    error_message TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS case_payloads (
    case_id TEXT PRIMARY KEY,
    raw_detail_json TEXT NOT NULL,
    field_metadata_json TEXT NOT NULL,
    fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(case_id) REFERENCES cases(case_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS summaries (
    case_id TEXT PRIMARY KEY,
    inline_summary TEXT NOT NULL,
    detailed_summary TEXT NOT NULL,
    generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(case_id) REFERENCES cases(case_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS evaluations (
    case_id TEXT PRIMARY KEY,
    factual_accuracy_score INTEGER CHECK(factual_accuracy_score BETWEEN 1 AND 5),
    metadata_alignment_score INTEGER CHECK(metadata_alignment_score BETWEEN 1 AND 5),
    inline_conciseness_score INTEGER CHECK(inline_conciseness_score BETWEEN 1 AND 5),
    detailed_coverage_score INTEGER CHECK(detailed_coverage_score BETWEEN 1 AND 5),
    passed_guardrail BOOLEAN NOT NULL,
    reasoning_json TEXT NOT NULL,
    discrepancies_json TEXT NOT NULL,
    evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(case_id) REFERENCES cases(case_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_cases_status ON cases(status);
"""


# =====================================================================
# 3. ASYNC TOKEN MANAGER (AUTO-REFRESH & THREAD-SAFE LOCK)
# =====================================================================
class TokenManager:
    def __init__(self, token_name: str, fetch_func, buffer_seconds: int = TOKEN_REFRESH_BUFFER):
        self.token_name = token_name
        self.fetch_func = fetch_func
        self.buffer_seconds = buffer_seconds

        self._token: Optional[str] = None
        self._expires_at: float = 0.0
        self._lock = asyncio.Lock()

    def _get_jwt_expiration(self, token: str) -> float:
        """Parses JWT payload to find 'exp' claim."""
        try:
            payload_b64 = token.split(".")[1]
            payload_b64 += "=" * (-len(payload_b64) % 4)
            payload_data = json.loads(base64.b64decode(payload_b64).decode("utf-8"))
            return float(payload_data.get("exp", time.time() + 3600))
        except Exception:
            logging.warning(
                f"Could not parse JWT exp for {self.token_name}. Defaulting to 1 hour validity."
            )
            return time.time() + 3600

    async def get_token(self, client: httpx.AsyncClient) -> str:
        """Returns valid cached token, or fetches new one under lock if expired."""
        current_time = time.time()

        # Fast path
        if self._token and (self._expires_at - current_time > self.buffer_seconds):
            return self._token

        # Slow path under lock
        async with self._lock:
            if self._token and (self._expires_at - time.time() > self.buffer_seconds):
                return self._token

            logging.info(f"🔑 [{self.token_name}] Token expired/missing. Refreshing token...")
            new_token = await self.fetch_func(client)

            self._token = new_token
            self._expires_at = self._get_jwt_expiration(new_token)

            remaining_mins = (self._expires_at - time.time()) / 60
            logging.info(
                f"✅ [{self.token_name}] New token acquired. Valid for {remaining_mins:.1f} minutes."
            )

            return self._token


# Auth fetch functions
async def fetch_faith_token_from_api(client: httpx.AsyncClient) -> str:
    """API call to acquire Faith ******"""
    resp = await client.post(
        FAITH_AUTH_ENDPOINT,
        json={"client_id": FAITH_CLIENT_ID, "client_secret": FAITH_CLIENT_SECRET},
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


async def fetch_oidc_token_via_java(client: httpx.AsyncClient) -> str:
    """Executes local Java utility to fetch Databricks OIDC JWT using JKS Truststore."""

    def _run_java():
        cmd = ["java", "-jar", OIDC_JAR_PATH, "--keystore", OIDC_KEYSTORE]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return result.stdout.strip()

    # Offload blocking Java CLI execution to a thread pool
    return await asyncio.to_thread(_run_java)


# Instantiate token managers
faith_token_manager = TokenManager("FaithToken", fetch_faith_token_from_api)
oidc_token_manager = TokenManager("DatabricksOIDCToken", fetch_oidc_token_via_java)


# =====================================================================
# 4. DATABASE HELPERS
# =====================================================================
async def init_db():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.executescript(SCHEMA_SQL)
        await db.commit()


async def seed_cases(case_ids: List[str]):
    async with aiosqlite.connect(DB_PATH) as db:
        for cid in case_ids:
            await db.execute(
                "INSERT OR IGNORE INTO cases (case_id, status) VALUES (?, 'PENDING')", (cid,)
            )
        await db.commit()


async def update_case_status(
    db: aiosqlite.Connection, case_id: str, status: str, error: Optional[str] = None
):
    await db.execute(
        "UPDATE cases SET status = ?, error_message = ?, updated_at = CURRENT_TIMESTAMP WHERE case_id = ?",
        (status, error, case_id),
    )
    await db.commit()


# =====================================================================
# 5. EXTERNAL API INTEGRATIONS
# =====================================================================
async def fetch_case_data(
    client: httpx.AsyncClient, case_id: str, faith_token: str
) -> Dict[str, Any]:
    """Fetch Case Detail & Field Metadata via GraphQL."""
    query = """
    query GetCase($id: ID!) {
        caseDetail(id: $id) { id customerId financialValue status payloadLogs }
        caseMetadata { fieldName description dataType }
    }
    """
    headers = {"Authorization": f"******"}
    resp = await client.post(
        GRAPHQL_ENDPOINT,
        json={"query": query, "variables": {"id": case_id}},
        headers=headers,
    )
    resp.raise_for_status()
    data = resp.json()["data"]
    return {
        "detail": json.dumps(data["caseDetail"]),
        "metadata": json.dumps(data["caseMetadata"]),
    }


async def _invoke_qwen(
    client: httpx.AsyncClient,
    system_prompt: str,
    case_detail: str,
    metadata: str,
    oidc_token: str,
    result_key: str,
    max_retries: int,
    initial_backoff: float,
) -> str:
    """Single Qwen invocation with retry/backoff. Returns the string value of *result_key*."""
    headers = {
        "Authorization": f"******",
        "Content-Type": "application/json",
    }
    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Case Detail: {case_detail}\nField Metadata: {metadata}"},
        ],
        "temperature": SUM_TEMPERATURE,
        "max_tokens": SUM_MAX_TOKENS,
        "response_format": {"type": "json_object"},
    }

    last_error_detail = ""

    for attempt in range(1, max_retries + 1):
        try:
            logging.info(f"Databricks [{result_key}] attempt {attempt}/{max_retries}...")
            resp = await client.post(
                DATABRICKS_ENDPOINT,
                json=payload,
                headers=headers,
                timeout=httpx.Timeout(SUM_TIMEOUT, connect=SUM_CONNECT_TIMEOUT),
            )
            resp.raise_for_status()

            content = json.loads(resp.json()["choices"][0]["message"]["content"])
            return content[result_key]

        except httpx.TimeoutException as te:
            last_error_detail = (
                f"[Timeout] Attempt {attempt}/{max_retries} timed out after {SUM_TIMEOUT}s: {te}"
            )
            logging.warning(f"⚠️ {last_error_detail}")

        except httpx.HTTPStatusError as hse:
            status = hse.response.status_code
            last_error_detail = (
                f"[HTTP {status}] Attempt {attempt}/{max_retries} failed. Body: {hse.response.text}"
            )
            logging.warning(f"⚠️ {last_error_detail}")
            if status in (400, 401, 403):
                raise RuntimeError(last_error_detail) from hse

        except Exception as e:
            last_error_detail = (
                f"[Unexpected Error] Attempt {attempt}/{max_retries}: {type(e).__name__} - {e}"
            )
            logging.warning(f"⚠️ {last_error_detail}")

        if attempt < max_retries:
            backoff = initial_backoff * (2 ** (attempt - 1))
            logging.info(f"Waiting {backoff:.1f}s before retrying Databricks [{result_key}]...")
            await asyncio.sleep(backoff)

    raise RuntimeError(
        f"Databricks [{result_key}] failed after {max_retries} attempts. Last error: {last_error_detail}"
    )


async def generate_summaries(
    client: httpx.AsyncClient,
    case_detail: str,
    metadata: str,
    oidc_token: str,
    max_retries: int = SUM_MAX_RETRIES,
    initial_backoff: float = SUM_INITIAL_BACKOFF,
) -> Dict[str, str]:
    """Makes two separate Qwen calls — one for the inline summary, one for the detailed summary."""
    inline_summary = await _invoke_qwen(
        client, QWEN_INLINE_SYSTEM_PROMPT, case_detail, metadata, oidc_token,
        result_key="inline_summary", max_retries=max_retries, initial_backoff=initial_backoff,
    )
    detailed_summary = await _invoke_qwen(
        client, QWEN_DETAILED_SYSTEM_PROMPT, case_detail, metadata, oidc_token,
        result_key="detailed_summary", max_retries=max_retries, initial_backoff=initial_backoff,
    )
    return {"inline_summary": inline_summary, "detailed_summary": detailed_summary}


async def evaluate_summary(
    client: httpx.AsyncClient,
    case_detail: str,
    metadata: str,
    inline_sum: str,
    detailed_sum: str,
) -> Dict[str, Any]:
    """Evaluates generated summary quality using local Gemma LLM-as-a-Judge."""
    prompt = GEMMA_EVAL_PROMPT.format(
        case_detail=case_detail,
        field_metadata=metadata,
        inline_summary=inline_sum,
        detailed_summary=detailed_sum,
    )
    payload = {
        "model": EVAL_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": EVAL_TEMPERATURE,
        "response_format": {"type": "json_object"},
    }
    resp = await client.post(GEMMA_LOCAL_ENDPOINT, json=payload, timeout=EVAL_TIMEOUT)
    resp.raise_for_status()
    result = resp.json()
    return json.loads(result["choices"][0]["message"]["content"])


# =====================================================================
# 6. WORKER PIPELINE & PROCESSOR
# =====================================================================
async def process_single_case(case_id: str, sem: asyncio.Semaphore):
    async with sem:
        async with aiosqlite.connect(DB_PATH) as db:
            # 1. Checkpoint Check: Skip if already COMPLETED
            async with db.execute(
                "SELECT status FROM cases WHERE case_id = ?", (case_id,)
            ) as cursor:
                row = await cursor.fetchone()
                if row and row[0] == "COMPLETED":
                    logging.info(f"⏩ Skipping case {case_id} (already COMPLETED)")
                    return

            logging.info(f"▶️ Starting processing for case {case_id}...")

            async with httpx.AsyncClient() as client:
                try:
                    # 2. Acquire Faith Token & Fetch Data
                    faith_token = await faith_token_manager.get_token(client)
                    raw_data = await fetch_case_data(client, case_id, faith_token)

                    await db.execute(
                        "INSERT OR REPLACE INTO case_payloads "
                        "(case_id, raw_detail_json, field_metadata_json) VALUES (?, ?, ?)",
                        (case_id, raw_data["detail"], raw_data["metadata"]),
                    )
                    await update_case_status(db, case_id, "FETCHED")

                    # 3. Acquire Databricks OIDC Token & Generate Summaries (with Retries)
                    oidc_token = await oidc_token_manager.get_token(client)
                    sums = await generate_summaries(
                        client, raw_data["detail"], raw_data["metadata"], oidc_token
                    )

                    await db.execute(
                        "INSERT OR REPLACE INTO summaries "
                        "(case_id, inline_summary, detailed_summary) VALUES (?, ?, ?)",
                        (case_id, sums["inline_summary"], sums["detailed_summary"]),
                    )
                    await update_case_status(db, case_id, "SUMMARIZED")

                    # 4. Evaluate Quality with Local Gemma
                    eval_res = await evaluate_summary(
                        client,
                        raw_data["detail"],
                        raw_data["metadata"],
                        sums["inline_summary"],
                        sums["detailed_summary"],
                    )

                    await db.execute(
                        """INSERT OR REPLACE INTO evaluations
                           (case_id, factual_accuracy_score, metadata_alignment_score,
                            inline_conciseness_score, detailed_coverage_score,
                            passed_guardrail, reasoning_json, discrepancies_json)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            case_id,
                            eval_res["factual_accuracy_score"],
                            eval_res["metadata_alignment_score"],
                            eval_res["inline_conciseness_score"],
                            eval_res["detailed_coverage_score"],
                            eval_res["passed_guardrail"],
                            json.dumps(eval_res.get("reasoning", {})),
                            json.dumps(eval_res.get("discrepancies_found", [])),
                        ),
                    )

                    # Mark Case Complete
                    await update_case_status(db, case_id, "COMPLETED")
                    logging.info(f"🎉 Successfully completed case {case_id}")

                except Exception as e:
                    error_msg = f"Failed processing case {case_id}: {e}"
                    logging.error(f"❌ {error_msg}")
                    await update_case_status(db, case_id, "FAILED", error=error_msg)


# =====================================================================
# 7. ENTRY POINT
# =====================================================================
async def main():
    # Initialize database tables & WAL mode
    await init_db()

    # Target batch of case IDs resolved from config
    target_case_ids = resolve_case_ids()
    await seed_cases(target_case_ids)

    # Bounded concurrency semaphore
    sem = asyncio.Semaphore(MAX_CONCURRENT_CASES)

    tasks = [process_single_case(cid, sem) for cid in target_case_ids]

    await asyncio.gather(*tasks)


if __name__ == "__main__":
    asyncio.run(main())
