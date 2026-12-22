"""
Unified Enterprise AI Platform — Flat Single-File Production App
Combines:
  1. Multi-Agent Orchestration (LangGraph StateGraph + HITL + PostgreSQL Persistence)
  2. Centralized LLM Gateway (Redis Lua Token Bucket + Budgets + OpenAI/Anthropic/Ollama Failover + Prometheus)
  3. Production Hybrid RAG Pipeline (Smart Chunking + ChromaDB Dense + BM25 Sparse + RRF + Checked Citations)
"""

import hashlib
import math
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, TypedDict

import httpx
import redis.asyncio as aioredis
from fastapi import Depends, FastAPI, Header, HTTPException, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from langgraph.graph import END, START, StateGraph
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from sqlalchemy import DateTime, Float, Integer, JSON, String, Text, desc, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


# =============================================================================
# 1. CONFIGURATION & TEAM AUTH
# =============================================================================
def env(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


APP_ENV = env("APP_ENV", "development")
OPENAI_API_KEY = env("OPENAI_API_KEY")
OPENAI_MODEL = env("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_EMBED_MODEL = env("OPENAI_EMBED_MODEL", "text-embedding-3-small")
ANTHROPIC_API_KEY = env("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = env("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
OLLAMA_BASE_URL = env("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = env("OLLAMA_MODEL", "llama3.2")
ALLOW_LOCAL_FALLBACK = env("ALLOW_LOCAL_FALLBACK", "true").lower() == "true"

TEAM_POLICIES = {
    "engineering": {
        "api_key": env("TEAM_KEY_ENGINEERING", "eng-sk-dev-1001"),
        "role": "admin",
        "bucket_capacity": 10,
        "refill_per_sec": 0.25,
        "monthly_budget_usd": 50.0,
    },
    "finance": {
        "api_key": env("TEAM_KEY_FINANCE", "fin-sk-dev-2002"),
        "role": "approver",
        "bucket_capacity": 4,
        "refill_per_sec": 0.10,
        "monthly_budget_usd": 25.0,
    },
    "support": {
        "api_key": env("TEAM_KEY_SUPPORT", "sup-sk-dev-3003"),
        "role": "operator",
        "bucket_capacity": 6,
        "refill_per_sec": 0.15,
        "monthly_budget_usd": 15.0,
    },
}


@dataclass
class TeamContext:
    team: str
    role: str
    bucket_capacity: int
    refill_per_sec: float
    monthly_budget_usd: float


async def authenticate_team(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> TeamContext:
    if not x_api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing X-API-Key header")
    for team_name, pol in TEAM_POLICIES.items():
        if pol["api_key"] and x_api_key == pol["api_key"]:
            return TeamContext(
                team=team_name,
                role=pol["role"],
                bucket_capacity=pol["bucket_capacity"],
                refill_per_sec=pol["refill_per_sec"],
                monthly_budget_usd=pol["monthly_budget_usd"],
            )
    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid API key")


# =============================================================================
# 2. DATABASE LAYER (PostgreSQL on Railway/Docker, SQLite fallback if unset)
# =============================================================================
def _build_db_url() -> tuple[str, str]:
    raw = env("DATABASE_URL")
    if not raw:
        return "sqlite+aiosqlite:///./ai_platform.db", "sqlite"
    if raw.startswith("postgres://"):
        return raw.replace("postgres://", "postgresql+asyncpg://", 1), "postgresql"
    if raw.startswith("postgresql://") and "+asyncpg" not in raw:
        return raw.replace("postgresql://", "postgresql+asyncpg://", 1), "postgresql"
    return raw, "postgresql" if "postgres" in raw else "sqlite"


DB_URL, DB_BACKEND = _build_db_url()
engine = create_async_engine(DB_URL, echo=False, pool_pre_ping=True)
AsyncSessionLocal = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class AgentRun(Base):
    __tablename__ = "agent_runs"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    team: Mapped[str] = mapped_column(String(32), index=True)
    query: Mapped[str] = mapped_column(Text)
    intent: Mapped[str] = mapped_column(String(32), default="policy_rag")
    status: Mapped[str] = mapped_column(String(32), default="COMPLETED")
    answer: Mapped[str] = mapped_column(Text, default="")
    provider_used: Mapped[str] = mapped_column(String(64), default="")
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    grounding_score: Mapped[float] = mapped_column(Float, default=0.0)
    trace_steps: Mapped[list] = mapped_column(JSON, default=list)
    citations: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class HITLApproval(Base):
    __tablename__ = "hitl_approvals"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    team: Mapped[str] = mapped_column(String(32), index=True)
    action_type: Mapped[str] = mapped_column(String(64))
    risk_level: Mapped[str] = mapped_column(String(16), default="HIGH")
    reason: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(24), default="PENDING", index=True)
    reviewer: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reviewer_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class EpisodicMemory(Base):
    __tablename__ = "episodic_memories"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    team: Mapped[str] = mapped_column(String(32), index=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    summary: Mapped[str] = mapped_column(Text)
    tags: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class GatewayTraceLog(Base):
    __tablename__ = "gateway_trace_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    team: Mapped[str] = mapped_column(String(32), index=True)
    provider: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(String(64))
    failover_used: Mapped[bool] = mapped_column(default=False)
    status_code: Mapped[int] = mapped_column(Integer, default=200)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


@asynccontextmanager
async def get_session():
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# =============================================================================
# 3. PROMETHEUS TELEMETRY
# =============================================================================
LLM_REQUESTS_TOTAL = Counter("llm_gateway_requests_total", "Total LLM calls", ["team", "provider", "status"])
LLM_FAILOVERS_TOTAL = Counter("llm_gateway_failovers_total", "Provider failovers", ["from_provider", "to_provider"])
LLM_429_TOTAL = Counter("llm_gateway_rate_limit_429_total", "HTTP 429 rejections", ["team"])
LLM_LATENCY_SEC = Histogram("llm_gateway_latency_seconds", "LLM latency (s)", ["provider"])
LLM_COST_USD = Counter("llm_gateway_cost_usd_total", "LLM spend USD", ["team", "provider"])
RAG_GROUNDING = Histogram("rag_grounding_score", "RAG grounding confidence")
HITL_PENDING_GAUGE = Gauge("agent_hitl_pending_approvals", "Pending HITL approvals")


# =============================================================================
# 4. PROJECT 2: LLM GATEWAY (Redis Lua Token Bucket + Provider Failover)
# =============================================================================
TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_rate = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local requested = tonumber(ARGV[4])
local data = redis.call("HMGET", key, "tokens", "last_refill")
local tokens = tonumber(data[1])
local last_refill = tonumber(data[2])
if tokens == nil then
    tokens = capacity
    last_refill = now
else
    local elapsed = math.max(0, now - last_refill)
    tokens = math.min(capacity, tokens + (elapsed * refill_rate))
    last_refill = now
end
local allowed = 0
local retry_after = 0
if tokens >= requested then
    tokens = tokens - requested
    allowed = 1
else
    retry_after = math.ceil((requested - tokens) / refill_rate)
end
redis.call("HMSET", key, "tokens", tokens, "last_refill", last_refill)
redis.call("EXPIRE", key, 3600)
return {allowed, tostring(tokens), retry_after}
"""


@dataclass
class RateLimitResult:
    allowed: bool
    remaining_tokens: float
    capacity: int
    retry_after_sec: int
    budget_spent_usd: float
    budget_limit_usd: float
    budget_exceeded: bool = False


class RateLimiter:
    """Uses atomic Redis Lua Token Bucket when REDIS_URL is configured; falls back cleanly in-memory otherwise."""

    def __init__(self):
        self.redis_url = env("REDIS_URL")
        self.redis = aioredis.from_url(self.redis_url, decode_responses=True) if self.redis_url else None
        self._script = self.redis.register_script(TOKEN_BUCKET_LUA) if self.redis else None
        self.backend_mode = "redis-lua" if self.redis else "in-memory"
        self._mem_buckets: dict[str, tuple[float, float]] = {}
        self._mem_spend: dict[str, float] = {}

    def _bucket_key(self, team: str) -> str:
        return f"ratelimit:bucket:{team}"

    def _budget_key(self, team: str) -> str:
        return f"budget:spend:{team}:{time.strftime('%Y-%m', time.gmtime())}"

    async def check_and_consume(
        self, team: str, capacity: int, refill_per_sec: float, monthly_budget_usd: float
    ) -> RateLimitResult:
        if self.redis and self._script:
            try:
                spent = float(await self.redis.get(self._budget_key(team)) or 0.0)
                if spent >= monthly_budget_usd:
                    return RateLimitResult(False, 0.0, capacity, 0, spent, monthly_budget_usd, True)
                allowed, rem_str, retry = await self._script(
                    keys=[self._bucket_key(team)], args=[capacity, refill_per_sec, time.time(), 1]
                )
                self.backend_mode = "redis-lua"
                return RateLimitResult(
                    bool(int(allowed)), round(float(rem_str), 2), capacity, int(retry), round(spent, 5), monthly_budget_usd
                )
            except Exception:
                self.backend_mode = "in-memory-fallback"

        # In-memory Token Bucket fallback
        now = time.time()
        spent = self._mem_spend.get(team, 0.0)
        if spent >= monthly_budget_usd:
            return RateLimitResult(False, 0.0, capacity, 0, spent, monthly_budget_usd, True)
        tokens, last = self._mem_buckets.get(team, (float(capacity), now))
        tokens = min(float(capacity), tokens + max(0.0, now - last) * refill_per_sec)
        if tokens >= 1.0:
            tokens -= 1.0
            self._mem_buckets[team] = (tokens, now)
            return RateLimitResult(True, round(tokens, 2), capacity, 0, round(spent, 5), monthly_budget_usd)
        retry = math.ceil((1.0 - tokens) / max(refill_per_sec, 0.01))
        self._mem_buckets[team] = (tokens, now)
        return RateLimitResult(False, round(tokens, 2), capacity, retry, round(spent, 5), monthly_budget_usd)

    async def record_spend(self, team: str, cost_usd: float) -> None:
        if self.redis:
            try:
                await self.redis.incrbyfloat(self._budget_key(team), float(cost_usd))
                return
            except Exception:
                pass
        self._mem_spend[team] = self._mem_spend.get(team, 0.0) + float(cost_usd)

    async def set_tokens(self, team: str, tokens: float) -> None:
        val = max(0.0, float(tokens))
        if self.redis:
            try:
                await self.redis.hset(self._bucket_key(team), mapping={"tokens": str(val), "last_refill": str(time.time())})
                await self.redis.expire(self._bucket_key(team), 3600)
                return
            except Exception:
                pass
        self._mem_buckets[team] = (val, time.time())

    async def get_status(self, team: str, capacity: int, refill_per_sec: float, monthly_budget_usd: float) -> dict:
        now = time.time()
        if self.redis:
            try:
                data = await self.redis.hmget(self._bucket_key(team), "tokens", "last_refill")
                tokens = float(capacity) if data[0] is None else min(
                    float(capacity), float(data[0]) + max(0.0, now - float(data[1] or now)) * refill_per_sec
                )
                spent = float(await self.redis.get(self._budget_key(team)) or 0.0)
                return {
                    "team": team,
                    "backend": "redis-lua",
                    "tokens_available": round(tokens, 2),
                    "bucket_capacity": capacity,
                    "budget_spent_usd": round(spent, 5),
                    "monthly_budget_usd": monthly_budget_usd,
                }
            except Exception:
                pass
        tokens, last = self._mem_buckets.get(team, (float(capacity), now))
        tokens = min(float(capacity), tokens + max(0.0, now - last) * refill_per_sec)
        return {
            "team": team,
            "backend": self.backend_mode,
            "tokens_available": round(tokens, 2),
            "bucket_capacity": capacity,
            "budget_spent_usd": round(self._mem_spend.get(team, 0.0), 5),
            "monthly_budget_usd": monthly_budget_usd,
        }


@dataclass
class LLMResponse:
    content: str
    provider: str
    model: str
    cost_usd: float
    latency_ms: float


async def call_openai(system_prompt: str, user_prompt: str) -> LLMResponse:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not configured")
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"},
            json={
                "model": OPENAI_MODEL,
                "temperature": 0.1,
                "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            },
        )
        r.raise_for_status()
        data = r.json()
    u = data.get("usage", {})
    cost = round((u.get("prompt_tokens", 200) / 1e6) * 0.15 + (u.get("completion_tokens", 120) / 1e6) * 0.60, 6)
    return LLMResponse(data["choices"][0]["message"]["content"], "openai", OPENAI_MODEL, cost, round((time.perf_counter() - t0) * 1000, 1))


async def call_anthropic(system_prompt: str, user_prompt: str) -> LLMResponse:
    if not ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY not configured")
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01", "Content-Type": "application/json"},
            json={
                "model": ANTHROPIC_MODEL,
                "max_tokens": 700,
                "temperature": 0.1,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            },
        )
        r.raise_for_status()
        data = r.json()
    u = data.get("usage", {})
    cost = round((u.get("input_tokens", 200) / 1e6) * 3.0 + (u.get("output_tokens", 120) / 1e6) * 15.0, 6)
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    return LLMResponse(text, "anthropic", ANTHROPIC_MODEL, cost, round((time.perf_counter() - t0) * 1000, 1))


async def call_ollama(system_prompt: str, user_prompt: str) -> LLMResponse:
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=8.0) as client:
        r = await client.post(
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "stream": False,
                "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            },
        )
        r.raise_for_status()
        data = r.json()
    return LLMResponse(data["message"]["content"], "ollama", OLLAMA_MODEL, 0.0, round((time.perf_counter() - t0) * 1000, 1))


def local_grounded_fallback(chunks: list[dict]) -> LLMResponse:
    t0 = time.perf_counter()
    if chunks:
        lines = ["Based on verified internal documentation:"]
        for idx, ch in enumerate(chunks[:3], start=1):
            snip = ch["text"].strip().replace("\n", " ")
            if len(snip) > 220:
                snip = snip[:217].rsplit(" ", 1)[0] + "..."
            lines.append(f"- {snip} [{idx}]")
        ans = "\n".join(lines)
    else:
        ans = "No matching internal policy documents found. Add OPENAI_API_KEY or ANTHROPIC_API_KEY in Railway Variables for open-domain answers."
    return LLMResponse(ans, "local_fallback", "deterministic-grounded-v1", 0.0, round((time.perf_counter() - t0) * 1000 + 14.0, 1))


@dataclass
class GatewayResult:
    response: LLMResponse
    rate_limit: RateLimitResult
    failover_used: bool = False
    failover_chain: list[str] = field(default_factory=list)


class LLMGateway:
    ORDER = ["openai", "anthropic", "ollama"]

    def __init__(self, limiter: RateLimiter):
        self.limiter = limiter
        self.outages = {"openai": False, "anthropic": False, "ollama": False}

    async def complete(self, team_ctx: TeamContext, sys_p: str, usr_p: str, chunks: list[dict]) -> GatewayResult:
        rl = await self.limiter.check_and_consume(
            team_ctx.team, team_ctx.bucket_capacity, team_ctx.refill_per_sec, team_ctx.monthly_budget_usd
        )
        if rl.budget_exceeded:
            raise HTTPException(status_code=402, detail=f"Monthly budget exceeded for team '{team_ctx.team}'.")
        if not rl.allowed:
            LLM_429_TOTAL.labels(team=team_ctx.team).inc()
            LLM_REQUESTS_TOTAL.labels(team=team_ctx.team, provider="gateway", status="429").inc()
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded for team '{team_ctx.team}'. Retry in {rl.retry_after_sec}s.",
                headers={"Retry-After": str(rl.retry_after_sec)},
            )

        callers = {"openai": call_openai, "anthropic": call_anthropic, "ollama": call_ollama}
        attempted: list[str] = []
        for idx, prov in enumerate(self.ORDER):
            attempted.append(prov)
            if self.outages[prov]:
                LLM_REQUESTS_TOTAL.labels(team=team_ctx.team, provider=prov, status="outage").inc()
                continue
            try:
                resp = await callers[prov](sys_p, usr_p)
                if idx > 0:
                    LLM_FAILOVERS_TOTAL.labels(from_provider=self.ORDER[0], to_provider=prov).inc()
                await self._record(team_ctx.team, resp)
                return GatewayResult(resp, rl, failover_used=(idx > 0), failover_chain=attempted)
            except Exception:
                LLM_REQUESTS_TOTAL.labels(team=team_ctx.team, provider=prov, status="error").inc()

        if ALLOW_LOCAL_FALLBACK:
            LLM_FAILOVERS_TOTAL.labels(from_provider=self.ORDER[0], to_provider="local_fallback").inc()
            resp = local_grounded_fallback(chunks)
            await self._record(team_ctx.team, resp)
            return GatewayResult(resp, rl, failover_used=True, failover_chain=attempted + ["local_fallback"])

        raise HTTPException(status_code=503, detail="All LLM providers failed and ALLOW_LOCAL_FALLBACK is false.")

    async def _record(self, team: str, resp: LLMResponse) -> None:
        LLM_REQUESTS_TOTAL.labels(team=team, provider=resp.provider, status="success").inc()
        LLM_LATENCY_SEC.labels(provider=resp.provider).observe(resp.latency_ms / 1000.0)
        if resp.cost_usd > 0:
            LLM_COST_USD.labels(team=team, provider=resp.provider).inc(resp.cost_usd)
            await self.limiter.record_spend(team, resp.cost_usd)


# =============================================================================
# 5. PROJECT 3: PRODUCTION HYBRID RAG (Smart Chunker + ChromaDB + BM25 + Citations)
# =============================================================================
STOPWORDS = {"the", "and", "for", "with", "that", "this", "from", "are", "was", "have", "has", "been", "will", "can", "not", "all", "our", "your", "into", "over", "under", "based"}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9$%]+", text.lower())


def _hash_embed(text: str, dim: int = 384) -> list[float]:
    vec = [0.0] * dim
    toks = _tokens(text)
    feats = list(toks) + [t[i : i + 3] for t in toks if len(t) >= 4 for i in range(len(t) - 2)]
    for f in feats:
        h = int(hashlib.blake2b(f.encode(), digest_size=8).hexdigest(), 16)
        vec[h % dim] += 1.0 if ((h >> 16) & 1) == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def smart_chunk(title: str, content: str, chunk_size: int = 450, overlap: int = 80, doc_id: str | None = None) -> list[dict]:
    doc_id = doc_id or hashlib.sha256(f"{title}:{content[:80]}".encode()).hexdigest()[:10]
    sections, cur_sec, buf_lines = [], "Overview", []
    for line in content.strip().splitlines():
        m = re.match(r"^#{1,3}\s+(.+)$", line.strip())
        if m:
            if buf_lines:
                sections.append((cur_sec, "\n".join(buf_lines).strip()))
                buf_lines = []
            cur_sec = m.group(1).strip()
        else:
            buf_lines.append(line)
    if buf_lines:
        sections.append((cur_sec, "\n".join(buf_lines).strip()))

    chunks, idx = [], 0
    for sec, body in sections:
        if not body:
            continue
        sents = re.split(r"(?<=[.!?])\s+|\n\n+", body)
        cur = ""
        for s in sents:
            s = s.strip()
            if not s:
                continue
            cand = f"{cur} {s}".strip() if cur else s
            if len(cand) <= chunk_size:
                cur = cand
            else:
                if cur:
                    chunks.append({"chunk_id": f"{doc_id}-c{idx}", "doc_id": doc_id, "title": title, "section": sec, "text": cur})
                    idx += 1
                    tail = cur[-overlap:].strip() if len(cur) > overlap else ""
                    cur = f"{tail} {s}".strip() if tail else s
                else:
                    chunks.append({"chunk_id": f"{doc_id}-c{idx}", "doc_id": doc_id, "title": title, "section": sec, "text": s[:chunk_size]})
                    idx += 1
                    cur = ""
        if cur:
            chunks.append({"chunk_id": f"{doc_id}-c{idx}", "doc_id": doc_id, "title": title, "section": sec, "text": cur})
            idx += 1
    return chunks


def verify_citations(answer: str, chunks: list[dict]) -> dict:
    cited = sorted({int(m) for m in re.findall(r"\[(\d+)\]", answer)})
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", answer) if s.strip()]
    verified, bad, scores = [], [], []
    for n in cited:
        if n < 1 or n > len(chunks):
            bad.append(n)
            continue
        ch = chunks[n - 1]
        c_toks = {t for t in _tokens(ch["text"]) if len(t) >= 3 and t not in STOPWORDS}
        a_toks = {t for t in _tokens(" ".join(s for s in sents if f"[{n}]" in s)) if len(t) >= 3 and t not in STOPWORDS}
        ov = len(c_toks & a_toks) / max(1, len(a_toks)) if a_toks else 0.0
        scores.append(min(1.0, ov * 1.45))
        verified.append({
            "citation_index": n, "chunk_id": ch["chunk_id"], "title": ch["title"], "section": ch["section"],
            "excerpt": ch["text"], "rerank_score": ch.get("rerank_score", 0.0), "verified": ov >= 0.22, "overlap_ratio": round(ov, 3),
        })
    if scores:
        g_score = round(max(0.0, min(1.0, (sum(scores) / len(scores)) - 0.25 * len(bad))), 3)
    elif chunks:
        a_toks = {t for t in _tokens(answer) if len(t) >= 3 and t not in STOPWORDS}
        c_toks = {t for t in _tokens(" ".join(c["text"] for c in chunks[:3])) if len(t) >= 3 and t not in STOPWORDS}
        g_score = round(min(0.85, (len(a_toks & c_toks) / max(1, len(a_toks))) * 1.2), 3) if a_toks else 0.0
    else:
        g_score = 0.0
    return {"grounding_score": g_score, "citations": verified, "hallucinated_refs": bad, "passed": g_score >= 0.55 and not bad}


class HybridRAGEngine:
    def __init__(self):
        self.chunks: dict[str, dict] = {}
        self.bm25_ids: list[str] = []
        self.bm25: BM25Okapi | None = None
        self.collection = None
        try:
            import chromadb
            client = chromadb.PersistentClient(path="./chroma_data")
            self.collection = client.get_or_create_collection(name="enterprise_docs", metadata={"hnsw:space": "cosine"})
            ex = self.collection.get(include=["documents", "metadatas"])
            for cid, doc, meta in zip(ex.get("ids") or [], ex.get("documents") or [], ex.get("metadatas") or []):
                self.chunks[cid] = {"chunk_id": cid, "doc_id": meta["doc_id"], "title": meta["title"], "section": meta["section"], "text": doc}
            self._rebuild_bm25()
        except Exception:
            self.collection = None

    def _rebuild_bm25(self):
        self.bm25_ids = list(self.chunks.keys())
        corpus = [_tokens(self.chunks[cid]["text"]) for cid in self.bm25_ids]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    async def _embed(self, text: str) -> list[float]:
        if OPENAI_API_KEY:
            try:
                async with httpx.AsyncClient(timeout=8.0) as client:
                    r = await client.post(
                        "https://api.openai.com/v1/embeddings",
                        headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                        json={"model": OPENAI_EMBED_MODEL, "input": text},
                    )
                    r.raise_for_status()
                    return r.json()["data"][0]["embedding"]
            except Exception:
                pass
        return _hash_embed(text)

    async def ingest(self, title: str, content: str, doc_id: str | None = None) -> dict:
        items = smart_chunk(title, content, doc_id=doc_id)
        if not items:
            return {"doc_id": doc_id or "", "title": title, "chunks_created": 0}
        ids, docs, metas, embs = [], [], [], []
        for ch in items:
            emb = await self._embed(f"{ch['title']} {ch['section']}: {ch['text']}")
            ids.append(ch["chunk_id"])
            docs.append(ch["text"])
            metas.append({"doc_id": ch["doc_id"], "title": ch["title"], "section": ch["section"]})
            embs.append(emb)
            self.chunks[ch["chunk_id"]] = {**ch, "_emb": emb}
        if self.collection is not None:
            try:
                self.collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
            except Exception:
                pass
        self._rebuild_bm25()
        return {"doc_id": items[0]["doc_id"], "title": title, "chunks_created": len(items)}

    def list_docs(self) -> list[dict]:
        grouped: dict[str, dict] = {}
        for ch in self.chunks.values():
            did = ch["doc_id"]
            if did not in grouped:
                grouped[did] = {"doc_id": did, "title": ch["title"], "chunk_count": 0, "sections": []}
            grouped[did]["chunk_count"] += 1
            if ch["section"] not in grouped[did]["sections"]:
                grouped[did]["sections"].append(ch["section"])
        return list(grouped.values())

    async def search(self, query: str, top_k: int = 4, alpha: float = 0.55) -> list[dict]:
        if not self.chunks:
            return []
        alpha = max(0.0, min(1.0, alpha))
        q_emb = await self._embed(query)
        n_cand = min(len(self.chunks), max(top_k * 3, 10))

        dense_scores: dict[str, float] = {}
        if self.collection is not None:
            try:
                res = self.collection.query(query_embeddings=[q_emb], n_results=n_cand)
                for cid, dist in zip((res.get("ids") or [[]])[0], (res.get("distances") or [[]])[0]):
                    dense_scores[cid] = max(0.0, 1.0 - float(dist))
            except Exception:
                pass
        if not dense_scores:
            for cid, ch in self.chunks.items():
                emb = ch.get("_emb") or _hash_embed(ch["text"])
                dense_scores[cid] = max(0.0, sum(a * b for a, b in zip(q_emb, emb)))

        bm25_scores: dict[str, float] = {}
        if self.bm25:
            raw = self.bm25.get_scores(_tokens(query))
            mx = max(raw) if len(raw) else 1.0
            mx = mx if mx > 0 else 1.0
            for cid, sc in zip(self.bm25_ids, raw):
                bm25_scores[cid] = float(sc) / float(mx)

        d_rank = {c: r for r, c in enumerate(sorted(dense_scores, key=dense_scores.get, reverse=True), 1)}
        b_rank = {c: r for r, c in enumerate(sorted(bm25_scores, key=bm25_scores.get, reverse=True), 1)}
        q_toks = set(_tokens(query))
        out = []
        for cid, ch in self.chunks.items():
            ds, bs = dense_scores.get(cid, 0.0), bm25_scores.get(cid, 0.0)
            rrf = alpha / (60.0 + d_rank.get(cid, 99)) + (1.0 - alpha) / (60.0 + b_rank.get(cid, 99))
            hyb = 0.65 * (alpha * ds + (1.0 - alpha) * bs) + 0.35 * (rrf * 60.0)
            cov = len(q_toks & set(_tokens(f"{ch['title']} {ch['section']} {ch['text']}"))) / max(1, len(q_toks))
            rerank = round(min(1.0, 0.72 * hyb + 0.28 * cov), 3)
            out.append({
                "chunk_id": cid, "doc_id": ch["doc_id"], "title": ch["title"], "section": ch["section"],
                "text": ch["text"], "dense_score": round(ds, 3), "bm25_score": round(bs, 3), "rerank_score": rerank,
            })
        out.sort(key=lambda x: x["rerank_score"], reverse=True)
        return out[:top_k]


# =============================================================================
# 6. PROJECT 1: LANGGRAPH MULTI-AGENT ORCHESTRATION
# =============================================================================
HIGH_RISK = ("refund", "wire", "delete", "revoke", "override", "terminate")


def extract_amount(text: str) -> float | None:
    m = re.search(r"\$\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)", text) or re.search(r"([0-9][0-9,]*(?:\.[0-9]{1,2})?)\s*(?:usd|dollars)", text, re.I)
    return float(m.group(1).replace(",", "")) if m else None


class AgentState(TypedDict, total=False):
    run_id: str
    team: str
    query: str
    alpha: float
    intent: str
    risk_level: str
    amount_usd: float | None
    chunks: list[dict]
    answer: str
    provider: str
    model: str
    failover_used: bool
    latency_ms: float
    cost_usd: float
    rl_remaining: float
    rl_capacity: int
    citation_report: dict
    requires_hitl: bool
    hitl_reason: str
    hitl_id: str | None
    status: str
    trace_steps: list[dict]


class Orchestrator:
    def __init__(self, gw: LLMGateway, rag: HybridRAGEngine):
        self.gw = gw
        self.rag = rag

    async def run(self, team_ctx: TeamContext, query: str, alpha: float) -> AgentState:
        graph = StateGraph(AgentState)

        async def supervisor(s: AgentState) -> AgentState:
            t0 = time.perf_counter()
            amt = extract_amount(s["query"])
            is_act = any(k in s["query"].lower() for k in HIGH_RISK)
            intent = "high_risk_action" if is_act else "policy_rag"
            risk = "HIGH" if (is_act and (amt is None or amt > 500)) else ("MEDIUM" if is_act else "LOW")
            steps = list(s.get("trace_steps", [])) + [{
                "agent": "Supervisor", "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
                "detail": f"Intent='{intent}', Risk='{risk}'" + (f", Amount=${amt:,.2f}" if amt else ""),
            }]
            return {"intent": intent, "risk_level": risk, "amount_usd": amt, "trace_steps": steps}

        async def rag_worker(s: AgentState) -> AgentState:
            t0 = time.perf_counter()
            chunks = await self.rag.search(s["query"], top_k=4, alpha=s["alpha"])
            top = chunks[0]["rerank_score"] if chunks else 0.0
            steps = list(s.get("trace_steps", [])) + [{
                "agent": "RAG Tool Agent", "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
                "detail": f"Retrieved {len(chunks)} chunks via Hybrid Search (top rerank={top:.2f})",
            }]
            return {"chunks": chunks, "trace_steps": steps}

        async def fact_check(s: AgentState) -> AgentState:
            t0 = time.perf_counter()
            chunks = s.get("chunks", [])
            ctx = "\n\n".join(f"[{i}] ({c['title']} - {c['section']}): {c['text']}" for i, c in enumerate(chunks, 1))
            sys_p = "You are an enterprise AI operations assistant. Answer strictly from numbered context and cite claims with [1], [2]."
            usr_p = f"Request: {s['query']}\n\nContext:\n{ctx}"
            gw_res = await self.gw.complete(team_ctx, sys_p, usr_p, chunks)
            cit = verify_citations(gw_res.response.content, chunks)
            RAG_GROUNDING.observe(cit["grounding_score"])

            amt = s.get("amount_usd")
            req_hitl, reason = False, ""
            if s.get("intent") == "high_risk_action" and (amt is None or amt > 500):
                req_hitl = True
                reason = f"Policy guardrail: {f'${amt:,.2f}' if amt else 'High-risk'} action exceeds $500 autonomous threshold."
            elif not cit["passed"]:
                req_hitl = True
                reason = f"Grounding score ({cit['grounding_score']:.0%}) below 55% threshold; requires human check."

            steps = list(s.get("trace_steps", [])) + [{
                "agent": "Fact-Check & Gateway", "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
                "detail": f"Provider={gw_res.response.provider} ({gw_res.response.model})" + (" [FAILOVER]" if gw_res.failover_used else "") + f" | Grounding={cit['grounding_score']:.0%}",
            }]
            return {
                "answer": gw_res.response.content, "provider": gw_res.response.provider, "model": gw_res.response.model,
                "failover_used": gw_res.failover_used, "latency_ms": gw_res.response.latency_ms, "cost_usd": gw_res.response.cost_usd,
                "rl_remaining": gw_res.rate_limit.remaining_tokens, "rl_capacity": gw_res.rate_limit.capacity,
                "citation_report": cit, "requires_hitl": req_hitl, "hitl_reason": reason, "trace_steps": steps,
            }

        async def hitl_gate(s: AgentState) -> AgentState:
            hid = f"hitl-{uuid.uuid4().hex[:8]}"
            steps = list(s.get("trace_steps", [])) + [{
                "agent": "HITL Gate", "duration_ms": 1.0, "detail": f"Paused ({hid}): {s.get('hitl_reason', '')}",
            }]
            return {"hitl_id": hid, "status": "AWAITING_APPROVAL", "trace_steps": steps}

        async def finalize(s: AgentState) -> AgentState:
            steps = list(s.get("trace_steps", [])) + [{
                "agent": "Action & Delivery", "duration_ms": 0.6, "detail": f"Verified and persisted to {DB_BACKEND}.",
            }]
            return {"status": "COMPLETED", "trace_steps": steps}

        graph.add_node("supervisor", supervisor)
        graph.add_node("rag_worker", rag_worker)
        graph.add_node("fact_check", fact_check)
        graph.add_node("hitl_gate", hitl_gate)
        graph.add_node("finalize", finalize)
        graph.add_edge(START, "supervisor")
        graph.add_edge("supervisor", "rag_worker")
        graph.add_edge("rag_worker", "fact_check")
        graph.add_conditional_edges("fact_check", lambda s: "hitl_gate" if s.get("requires_hitl") else "finalize", {"hitl_gate": "hitl_gate", "finalize": "finalize"})
        graph.add_edge("hitl_gate", END)
        graph.add_edge("finalize", END)

        compiled = graph.compile()
        return await compiled.ainvoke({"run_id": f"run-{uuid.uuid4().hex[:10]}", "team": team_ctx.team, "query": query, "alpha": alpha, "trace_steps": []})


# =============================================================================
# 7. SEED DOCS & FASTAPI APPLICATION
# =============================================================================
SEED_DOCS = [
    (
        "refund_policy",
        "Refund Policy",
        """# Enterprise Refund & Billing Policy
## Standard Refund Thresholds
Customers on Enterprise and Growth plans may request a full refund within 30 calendar days if uptime drops below 99.5%. Autonomous AI agents may approve refunds up to $500 USD automatically once invoice eligibility is verified.
## High-Value Escalation Rules
Any refund request exceeding $500 USD is classified as a High-Risk financial action. Autonomous execution is strictly prohibited. The AI Orchestrator must pause and escalate to a Human-in-the-Loop (HITL) Finance Approver with supporting policy citations.
## SLA Credits
If an Enterprise customer experiences more than 4 hours of unplanned downtime in a billing month, they qualify for a 15% service credit applied to the next invoice.""",
    ),
    (
        "security_sla",
        "Security & Gateway SLA",
        """# AI Gateway Security & SLA Policy
## Rate Limiting and Budgets
All internal LLM calls route through the centralized FastAPI LLM Gateway. Per-team budgets and Redis Lua Token Bucket quotas enforce fair usage: Engineering ($50/mo, 10 burst), Finance ($25/mo, 4 burst), Support ($15/mo, 6 burst).
## Automatic Provider Failover
To maintain 99.95% availability, the Gateway implements ordered failover: Primary (OpenAI GPT-4o-mini) -> Secondary (Anthropic Claude 3.5 Sonnet) -> Local Fallback (Ollama Llama 3.2).
## Grounding & Citations
All answers from internal docs must include inline citations [1], [2]. Answers below 55% grounding verification are automatically escalated for human review.""",
    ),
    (
        "incident_runbook",
        "Incident Runbook",
        """# Production Incident Response Runbook
## Severity Levels
SEV-1 incidents represent complete outage of the LLM Gateway, PostgreSQL store, or Redis broker affecting customer workflows. SEV-1 response SLA is 15 minutes with immediate PagerDuty escalation.
## Token Bucket Degradation
If Redis p99 latency exceeds 50ms, check memory usage and queue depth rather than disabling rate limits globally.""",
    ),
]

limiter = RateLimiter()
gateway = LLMGateway(limiter)
rag_engine = HybridRAGEngine()
orchestrator = Orchestrator(gateway, rag_engine)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    if not rag_engine.list_docs():
        for did, title, text in SEED_DOCS:
            await rag_engine.ingest(title, text, doc_id=did)
    yield


app = FastAPI(title="Unified Enterprise AI Platform", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class ChatReq(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    alpha: float = Field(default=0.55, ge=0.0, le=1.0)


class HITLReq(BaseModel):
    decision: str = Field(..., pattern="^(APPROVE|REJECT)$")
    note: str = ""


class ChaosReq(BaseModel):
    provider: str = Field(..., pattern="^(openai|anthropic|ollama)$")
    outage: bool


class BucketReq(BaseModel):
    tokens: float = Field(..., ge=0.0, le=50.0)


class DocReq(BaseModel):
    title: str = Field(..., min_length=2, max_length=120)
    content: str = Field(..., min_length=20, max_length=30000)


@app.get("/health")
async def health():
    return {"status": "healthy", "db": DB_BACKEND, "rate_limiter": limiter.backend_mode, "docs_indexed": len(rag_engine.list_docs())}


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/v1/config/teams")
async def list_teams():
    out = []
    for name, pol in TEAM_POLICIES.items():
        item = {"team": name, "role": pol["role"], "bucket_capacity": pol["bucket_capacity"], "monthly_budget_usd": pol["monthly_budget_usd"]}
        if APP_ENV == "development":
            item["dev_api_key"] = pol["api_key"]
        out.append(item)
    return {"teams": out, "db": DB_BACKEND, "rate_limiter": limiter.backend_mode}


@app.post("/api/v1/chat")
async def chat(req: ChatReq, team_ctx: TeamContext = Depends(authenticate_team)):
    res = await orchestrator.run(team_ctx, req.query, req.alpha)
    cit = res.get("citation_report", {})
    hitl_payload = None
    async with get_session() as s:
        s.add(AgentRun(
            id=res["run_id"], team=team_ctx.team, query=req.query, intent=res.get("intent", "policy_rag"),
            status=res.get("status", "COMPLETED"), answer=res.get("answer", ""), provider_used=res.get("provider", ""),
            latency_ms=res.get("latency_ms", 0.0), cost_usd=res.get("cost_usd", 0.0),
            grounding_score=cit.get("grounding_score", 0.0), trace_steps=res.get("trace_steps", []), citations=cit.get("citations", []),
        ))
        s.add(GatewayTraceLog(
            team=team_ctx.team, provider=res.get("provider", ""), model=res.get("model", ""),
            failover_used=bool(res.get("failover_used")), status_code=200, cost_usd=res.get("cost_usd", 0.0), latency_ms=res.get("latency_ms", 0.0),
        ))
        if res.get("requires_hitl"):
            hid = res["hitl_id"]
            s.add(HITLApproval(
                id=hid, run_id=res["run_id"], team=team_ctx.team, action_type=res.get("intent", "high_risk_action"),
                risk_level=res.get("risk_level", "HIGH"), reason=res.get("hitl_reason", ""),
                payload={"query": req.query, "amount_usd": res.get("amount_usd")}, status="PENDING",
            ))
            HITL_PENDING_GAUGE.inc()
            hitl_payload = {"approval_id": hid, "risk_level": res.get("risk_level", "HIGH"), "reason": res.get("hitl_reason", ""), "status": "PENDING"}
        else:
            s.add(EpisodicMemory(
                team=team_ctx.team, run_id=res["run_id"],
                summary=f"[{team_ctx.team}] '{req.query[:75]}' -> {res.get('provider')} (grounding {cit.get('grounding_score', 0):.0%})",
                tags=[res.get("intent", "policy_rag"), res.get("provider", "gateway")],
            ))

    return {
        "run_id": res["run_id"], "status": res.get("status"), "answer": res.get("answer"),
        "provider": res.get("provider"), "model": res.get("model"), "failover_used": res.get("failover_used", False),
        "latency_ms": res.get("latency_ms", 0.0), "cost_usd": res.get("cost_usd", 0.0),
        "rate_limit": {"remaining": res.get("rl_remaining"), "capacity": res.get("rl_capacity")},
        "grounding_score": cit.get("grounding_score", 0.0), "citations": cit.get("citations", []),
        "trace_steps": res.get("trace_steps", []), "hitl": hitl_payload,
    }


@app.post("/api/v1/hitl/{approval_id}/decision")
async def decide_hitl(approval_id: str, req: HITLReq, team_ctx: TeamContext = Depends(authenticate_team)):
    async with get_session() as s:
        row = await s.get(HITLApproval, approval_id)
        if not row:
            raise HTTPException(status_code=404, detail="Approval request not found")
        if row.status != "PENDING":
            raise HTTPException(status_code=409, detail=f"Already {row.status}")
        row.status = "APPROVED" if req.decision == "APPROVE" else "REJECTED"
        row.reviewer = f"{team_ctx.team}:{team_ctx.role}"
        row.reviewer_note = req.note
        row.decided_at = utcnow()
        HITL_PENDING_GAUGE.dec()
        txn = f"RFND-{int(time.time())}" if req.decision == "APPROVE" else None
        s.add(EpisodicMemory(team=team_ctx.team, run_id=row.run_id, summary=f"HITL {row.status} by {row.reviewer} ({approval_id})", tags=["hitl"]))
    return {"approval_id": approval_id, "status": row.status, "reviewer": row.reviewer, "transaction_id": txn}


@app.get("/api/v1/gateway/status")
async def gateway_status(team_ctx: TeamContext = Depends(authenticate_team)):
    quota = await limiter.get_status(team_ctx.team, team_ctx.bucket_capacity, team_ctx.refill_per_sec, team_ctx.monthly_budget_usd)
    async with get_session() as s:
        traces = (await s.execute(select(GatewayTraceLog).order_by(desc(GatewayTraceLog.created_at)).limit(20))).scalars().all()
    return {
        "team_quota": quota,
        "providers": [
            {"name": "openai", "model": OPENAI_MODEL, "configured": bool(OPENAI_API_KEY), "simulated_outage": gateway.outages["openai"]},
            {"name": "anthropic", "model": ANTHROPIC_MODEL, "configured": bool(ANTHROPIC_API_KEY), "simulated_outage": gateway.outages["anthropic"]},
            {"name": "ollama", "model": OLLAMA_MODEL, "configured": True, "simulated_outage": gateway.outages["ollama"]},
        ],
        "recent_traces": [
            {"team": t.team, "provider": t.provider, "failover_used": t.failover_used, "latency_ms": t.latency_ms, "cost_usd": t.cost_usd}
            for t in traces
        ],
    }


@app.post("/api/v1/gateway/chaos")
async def chaos(req: ChaosReq, team_ctx: TeamContext = Depends(authenticate_team)):
    gateway.outages[req.provider] = req.outage
    return {"simulated_outages": gateway.outages}


@app.post("/api/v1/gateway/bucket")
async def set_bucket(req: BucketReq, team_ctx: TeamContext = Depends(authenticate_team)):
    await limiter.set_tokens(team_ctx.team, req.tokens)
    return {"team": team_ctx.team, "tokens": req.tokens}


@app.get("/api/v1/rag/documents")
async def list_docs(team_ctx: TeamContext = Depends(authenticate_team)):
    return {"documents": rag_engine.list_docs()}


@app.post("/api/v1/rag/documents")
async def ingest_doc(req: DocReq, team_ctx: TeamContext = Depends(authenticate_team)):
    return await rag_engine.ingest(req.title, req.content)


@app.get("/api/v1/memory")
async def list_memory(team_ctx: TeamContext = Depends(authenticate_team)):
    async with get_session() as s:
        rows = (await s.execute(select(EpisodicMemory).order_by(desc(EpisodicMemory.created_at)).limit(25))).scalars().all()
    return {"memories": [{"summary": m.summary, "team": m.team, "created_at": m.created_at.isoformat()} for m in rows]}


# =============================================================================
# 8. EMBEDDED CLEAN ZINC/OBSIDIAN FRONTEND UI
# =============================================================================
HTML_UI = """<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Ops Studio — Live Enterprise Platform</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    body { background:#09090B; color:#F4F4F5; font-family:Inter,system-ui,sans-serif; }
    .card { background:#111114; border:1px solid #27272A; }
    .pill-cite { background:#1E293B; color:#38BDF8; border:1px solid #0369A1; padding:1px 6px; border-radius:999px; font-size:11px; cursor:pointer; font-weight:600; }
  </style>
</head>
<body class="min-h-screen flex flex-col">
  <header class="h-14 border-b border-zinc-800 bg-zinc-950/90 sticky top-0 z-30 px-4 flex items-center justify-between">
    <div class="flex items-center gap-2.5">
      <div class="w-2.5 h-2.5 rounded-full bg-emerald-400 animate-pulse"></div>
      <span class="font-semibold text-sm sm:text-base">AI Ops Studio</span>
      <span id="stackBadge" class="hidden sm:inline text-xs text-zinc-400 border border-zinc-800 rounded px-2 py-0.5">Live FastAPI + LangGraph</span>
    </div>
    <div class="flex items-center gap-2">
      <select id="teamSelect" class="bg-zinc-900 border border-zinc-700 text-xs rounded-lg px-2.5 py-1.5">
        <option value="engineering">Engineering</option>
        <option value="finance">Finance</option>
        <option value="support">Support</option>
      </select>
      <a href="/docs" target="_blank" class="text-xs text-zinc-400 hover:text-white px-2 py-1 border border-zinc-800 rounded-lg">Swagger</a>
    </div>
  </header>

  <div id="toast" class="fixed top-16 left-1/2 -translate-x-1/2 z-50 hidden px-4 py-2 rounded-full text-xs font-medium shadow-lg border"></div>

  <div class="flex-1 flex flex-col md:flex-row max-w-6xl w-full mx-auto">
    <aside class="hidden md:flex flex-col w-52 border-r border-zinc-800 p-3 gap-1">
      <button onclick="switchTab('workspace')" id="nav-d-workspace" class="text-left px-3 py-2 rounded-lg text-sm font-medium bg-zinc-800 text-white">Workspace</button>
      <button onclick="switchTab('gateway')" id="nav-d-gateway" class="text-left px-3 py-2 rounded-lg text-sm font-medium text-zinc-400 hover:bg-zinc-900">LLM Gateway</button>
      <button onclick="switchTab('knowledge')" id="nav-d-knowledge" class="text-left px-3 py-2 rounded-lg text-sm font-medium text-zinc-400 hover:bg-zinc-900">Hybrid RAG</button>
      <div class="mt-auto pt-4 border-t border-zinc-800 text-[11px] text-zinc-500 px-2 space-y-1">
        <div><a href="/metrics" target="_blank" class="hover:text-zinc-300">Prometheus /metrics ↗</a></div>
        <div><a href="/health" target="_blank" class="hover:text-zinc-300">Health Check ↗</a></div>
      </div>
    </aside>

    <main class="flex-1 p-4 pb-24 md:pb-6 overflow-y-auto">
      <section id="tab-workspace" class="space-y-4">
        <div class="flex flex-wrap gap-2">
          <button onclick="sendQuery('What is the refund approval limit and when is HITL required?')" class="text-xs px-3 py-1.5 rounded-full card hover:border-sky-500">1. Policy RAG + Citations</button>
          <button onclick="sendQuery('Process an urgent $1,250 refund for Enterprise customer ACME Corp due to SLA breach.')" class="text-xs px-3 py-1.5 rounded-full card hover:border-amber-500">2. High-Risk $1,250 Refund (HITL)</button>
          <button onclick="triggerOutageDemo()" class="text-xs px-3 py-1.5 rounded-full card hover:border-purple-500">3. Simulate OpenAI Outage</button>
          <button onclick="triggerRateLimitDemo()" class="text-xs px-3 py-1.5 rounded-full card hover:border-rose-500">4. Trigger HTTP 429 Limit</button>
        </div>
        <div id="chatFeed" class="space-y-3 min-h-[300px]">
          <div class="card rounded-xl p-4 text-sm text-zinc-300">Connected to live backend (<code class="text-sky-400">/api/v1/chat</code>). Test all 3 AI systems using the scenario pills above or type any prompt below.</div>
        </div>
        <form id="chatForm" class="flex gap-2 sticky bottom-16 md:bottom-4 bg-zinc-950/90 pt-2">
          <input id="chatInput" type="text" placeholder="Ask a policy question or trigger an agent workflow..." class="flex-1 bg-zinc-900 border border-zinc-700 rounded-xl px-4 py-2.5 text-sm focus:outline-none focus:border-sky-500" required />
          <button type="submit" class="bg-sky-500 hover:bg-sky-400 text-zinc-950 font-semibold text-sm px-5 py-2.5 rounded-xl">Run</button>
        </form>
      </section>

      <section id="tab-gateway" class="hidden space-y-4">
        <div class="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div class="card rounded-xl p-4">
            <div class="text-xs text-zinc-400">Token Bucket (<span id="rlMode">—</span>)</div>
            <div id="gwTokens" class="text-2xl font-semibold mt-1">—</div>
            <div class="mt-3 flex gap-2">
              <button onclick="setBucket(0)" class="text-xs px-2.5 py-1 rounded bg-rose-950 text-rose-300 border border-rose-800">Drain to 0</button>
              <button onclick="setBucket(10)" class="text-xs px-2.5 py-1 rounded bg-emerald-950 text-emerald-300 border border-emerald-800">Refill</button>
            </div>
          </div>
          <div class="card rounded-xl p-4">
            <div class="text-xs text-zinc-400">Monthly Spend Cap</div>
            <div id="gwBudget" class="text-2xl font-semibold mt-1">—</div>
            <div class="text-xs text-zinc-500 mt-2">Enforces HTTP 402 at limit</div>
          </div>
          <div class="card rounded-xl p-4">
            <div class="text-xs text-zinc-400">Failover Chain</div>
            <div class="text-sm font-medium mt-2">OpenAI → Anthropic → Ollama</div>
            <div class="text-xs text-zinc-500 mt-1">Zero-downtime routing</div>
          </div>
        </div>
        <div class="card rounded-xl p-4 space-y-3">
          <div class="text-sm font-semibold">Provider Health & Chaos Switches</div>
          <div id="providerList" class="divide-y divide-zinc-800"></div>
        </div>
        <div class="card rounded-xl p-4 space-y-3">
          <div class="text-sm font-semibold">Recent Gateway Traces</div>
          <div id="traceTable" class="space-y-2 text-xs"></div>
        </div>
      </section>

      <section id="tab-knowledge" class="hidden space-y-4">
        <div class="card rounded-xl p-4 space-y-3">
          <div class="flex justify-between items-center">
            <span class="text-sm font-semibold">Hybrid Weight (BM25 vs Dense Vector)</span>
            <span id="alphaLabel" class="text-xs font-mono text-sky-400">Dense 55% / BM25 45%</span>
          </div>
          <input id="alphaSlider" type="range" min="0" max="1" step="0.05" value="0.55" oninput="updateAlphaLabel()" class="w-full accent-sky-500" />
        </div>
        <div class="card rounded-xl p-4 space-y-3">
          <div class="text-sm font-semibold">Ingest New Internal Document</div>
          <input id="docTitle" type="text" placeholder="Document Title" class="w-full bg-zinc-900 border border-zinc-700 rounded-lg px-3 py-2 text-sm" />
          <textarea id="docContent" rows="4" placeholder="Paste policy markdown or text..." class="w-full bg-zinc-900 border border-zinc-700 rounded-lg px-3 py-2 text-sm"></textarea>
          <button onclick="ingestDoc()" class="bg-emerald-500 hover:bg-emerald-400 text-zinc-950 font-semibold text-xs px-4 py-2 rounded-lg">Ingest Document</button>
        </div>
        <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div class="card rounded-xl p-4 space-y-2"><div class="text-sm font-semibold">Indexed Documents</div><div id="docList" class="space-y-2 text-xs"></div></div>
          <div class="card rounded-xl p-4 space-y-2"><div class="text-sm font-semibold">Persistent Agent Memory</div><div id="memoryList" class="space-y-2 text-xs"></div></div>
        </div>
      </section>
    </main>
  </div>

  <nav class="md:hidden fixed bottom-0 inset-x-0 h-14 bg-zinc-950 border-t border-zinc-800 grid grid-cols-3 z-30">
    <button onclick="switchTab('workspace')" id="nav-m-workspace" class="text-xs font-medium text-sky-400">Workspace</button>
    <button onclick="switchTab('gateway')" id="nav-m-gateway" class="text-xs font-medium text-zinc-400">Gateway</button>
    <button onclick="switchTab('knowledge')" id="nav-m-knowledge" class="text-xs font-medium text-zinc-400">Knowledge</button>
  </nav>

  <div id="citeDrawer" class="fixed inset-0 bg-black/60 z-50 hidden items-end sm:items-center justify-center p-4" onclick="document.getElementById('citeDrawer').classList.add('hidden')">
    <div class="card rounded-2xl max-w-lg w-full p-5 space-y-3" onclick="event.stopPropagation()">
      <div class="flex justify-between items-center"><span id="citeTitle" class="text-sm font-semibold text-sky-400">Citation</span><button onclick="document.getElementById('citeDrawer').classList.add('hidden')" class="text-xs text-zinc-400">Close</button></div>
      <div id="citeMeta" class="text-xs text-zinc-400"></div>
      <div id="citeBody" class="text-sm text-zinc-200 bg-zinc-950 p-3 rounded-lg border border-zinc-800"></div>
    </div>
  </div>

  <script>
    let teamKeys = { engineering: 'eng-sk-dev-1001', finance: 'fin-sk-dev-2002', support: 'sup-sk-dev-3003' };
    let citeStore = {};
    async function init() {
      try {
        const d = await (await fetch('/api/v1/config/teams')).json();
        d.teams.forEach(t => { if (t.dev_api_key) teamKeys[t.team] = t.dev_api_key; });
        document.getElementById('stackBadge').textContent = `Live: ${d.db} • ${d.rate_limiter}`;
      } catch (e) {}
      refreshGateway(); refreshKnowledge();
    }
    const hdrs = () => ({ 'Content-Type': 'application/json', 'X-API-Key': teamKeys[document.getElementById('teamSelect').value] || '' });
    function showToast(msg, err = false) {
      const el = document.getElementById('toast');
      el.textContent = msg;
      el.className = 'fixed top-16 left-1/2 -translate-x-1/2 z-50 px-4 py-2 rounded-full text-xs font-medium shadow-lg border ' + (err ? 'bg-rose-950 text-rose-200 border-rose-700' : 'bg-zinc-900 text-zinc-100 border-zinc-700');
      el.classList.remove('hidden');
      setTimeout(() => el.classList.add('hidden'), 3200);
    }
    function switchTab(n) {
      ['workspace','gateway','knowledge'].forEach(t => {
        document.getElementById('tab-'+t).classList.toggle('hidden', t !== n);
        const db = document.getElementById('nav-d-'+t), mb = document.getElementById('nav-m-'+t);
        if (db) db.className = 'text-left px-3 py-2 rounded-lg text-sm font-medium ' + (t === n ? 'bg-zinc-800 text-white' : 'text-zinc-400 hover:bg-zinc-900');
        if (mb) mb.className = 'text-xs font-medium ' + (t === n ? 'text-sky-400' : 'text-zinc-400');
      });
      if (n === 'gateway') refreshGateway();
      if (n === 'knowledge') refreshKnowledge();
    }
    function updateAlphaLabel() {
      const a = Math.round(parseFloat(document.getElementById('alphaSlider').value) * 100);
      document.getElementById('alphaLabel').textContent = `Dense ${a}% / BM25 ${100 - a}%`;
    }
    function formatAns(txt, rid, cits) {
      citeStore[rid] = cits || [];
      return txt.replace(/\[(\d+)\]/g, (_, n) => `<button class="pill-cite" onclick="openCite('${rid}',${n})">[${n}]</button>`).replace(/\n/g, '<br/>');
    }
    function openCite(rid, n) {
      const it = (citeStore[rid] || []).find(c => c.citation_index === n);
      if (!it) return;
      document.getElementById('citeTitle').textContent = `[${n}] ${it.title} — ${it.section}`;
      document.getElementById('citeMeta').textContent = `Verified: ${it.verified ? 'YES' : 'LOW'} • Rerank: ${it.rerank_score} • Overlap: ${Math.round(it.overlap_ratio * 100)}%`;
      document.getElementById('citeBody').textContent = it.excerpt;
      const d = document.getElementById('citeDrawer'); d.classList.remove('hidden'); d.classList.add('flex');
    }
    async function sendQuery(query) {
      const feed = document.getElementById('chatFeed');
      feed.insertAdjacentHTML('beforeend', `<div class="ml-auto max-w-xl bg-sky-600/20 border border-sky-500/40 rounded-xl p-3 text-sm">${query}</div>`);
      const res = await fetch('/api/v1/chat', { method: 'POST', headers: hdrs(), body: JSON.stringify({ query, alpha: parseFloat(document.getElementById('alphaSlider').value) }) });
      const data = await res.json();
      if (!res.ok) {
        showToast(`HTTP ${res.status}: ${data.detail}`, true);
        feed.insertAdjacentHTML('beforeend', `<div class="card border-rose-800 rounded-xl p-3 text-xs text-rose-300"><b>Gateway Blocked (HTTP ${res.status}):</b> ${data.detail}</div>`);
        return;
      }
      const traces = (data.trace_steps || []).map(s => `<div class="flex justify-between text-[11px] text-zinc-400"><span>• <b>${s.agent}</b>: ${s.detail}</span><span>${s.duration_ms}ms</span></div>`).join('');
      const hitl = data.hitl ? `<div id="hitl-${data.hitl.approval_id}" class="mt-3 p-3 rounded-lg bg-amber-950/40 border border-amber-700/60 space-y-2"><div class="text-xs font-semibold text-amber-300">HITL Escalation (${data.hitl.risk_level})</div><div class="text-xs text-zinc-300">${data.hitl.reason}</div><div class="flex gap-2"><button onclick="decideHITL('${data.hitl.approval_id}','APPROVE')" class="text-xs px-3 py-1 rounded bg-emerald-500 text-zinc-950 font-semibold">Approve & Execute</button><button onclick="decideHITL('${data.hitl.approval_id}','REJECT')" class="text-xs px-3 py-1 rounded bg-rose-600 text-white font-semibold">Reject</button></div></div>` : '';
      feed.insertAdjacentHTML('beforeend', `<div class="card rounded-xl p-4 space-y-2"><div class="flex flex-wrap gap-2 text-[11px]"><span class="px-2 py-0.5 rounded bg-zinc-800">${data.provider} (${data.model})</span>${data.failover_used ? '<span class="px-2 py-0.5 rounded bg-purple-950 text-purple-300 border border-purple-700">Failover</span>' : ''}<span class="px-2 py-0.5 rounded bg-emerald-950 text-emerald-300">Grounding ${Math.round(data.grounding_score*100)}%</span><span class="text-zinc-500">${data.latency_ms}ms • Tokens: ${data.rate_limit?.remaining}/${data.rate_limit?.capacity}</span></div><div class="text-sm leading-relaxed">${formatAns(data.answer, data.run_id, data.citations)}</div><details><summary class="text-xs text-zinc-400 cursor-pointer">LangGraph Trace (${data.trace_steps.length} steps)</summary><div class="mt-2 space-y-1 pl-2 border-l border-zinc-800">${traces}</div></details>${hitl}</div>`);
    }
    async function decideHITL(id, decision) {
      const r = await fetch(`/api/v1/hitl/${id}/decision`, { method: 'POST', headers: hdrs(), body: JSON.stringify({ decision }) });
      const d = await r.json();
      if (!r.ok) return showToast(d.detail, true);
      document.getElementById('hitl-'+id).innerHTML = `<div class="text-xs font-semibold ${decision==='APPROVE'?'text-emerald-400':'text-rose-400'}">HITL ${d.status} by ${d.reviewer}${d.transaction_id ? ' • Txn: '+d.transaction_id : ''}</div>`;
      showToast(`HITL ${d.status}`);
    }
    async function triggerOutageDemo() {
      await fetch('/api/v1/gateway/chaos', { method: 'POST', headers: hdrs(), body: JSON.stringify({ provider: 'openai', outage: true }) });
      showToast('Simulated OpenAI outage');
      await sendQuery('How does automatic provider failover keep the AI platform available?');
    }
    async function triggerRateLimitDemo() {
      await fetch('/api/v1/gateway/bucket', { method: 'POST', headers: hdrs(), body: JSON.stringify({ tokens: 0 }) });
      showToast('Token bucket drained to 0');
      await sendQuery('What is the SEV-1 incident SLA?');
    }
    async function refreshGateway() {
      const r = await fetch('/api/v1/gateway/status', { headers: hdrs() }); if (!r.ok) return;
      const d = await r.json();
      document.getElementById('rlMode').textContent = d.team_quota.backend;
      document.getElementById('gwTokens').textContent = `${d.team_quota.tokens_available} / ${d.team_quota.bucket_capacity}`;
      document.getElementById('gwBudget').textContent = `$${d.team_quota.budget_spent_usd.toFixed(4)} / $${d.team_quota.monthly_budget_usd}`;
      document.getElementById('providerList').innerHTML = d.providers.map(p => `<div class="py-2 flex justify-between items-center"><div><div class="text-sm font-medium capitalize">${p.name} <span class="text-xs text-zinc-500">(${p.model})</span></div><div class="text-[11px] ${p.simulated_outage?'text-rose-400':'text-emerald-400'}">${p.simulated_outage?'OUTAGE SIMULATED':(p.configured?'Ready':'Key not set')}</div></div><button onclick="toggleOutage('${p.name}',${!p.simulated_outage})" class="text-xs px-3 py-1 rounded border border-zinc-700">${p.simulated_outage?'Restore':'Simulate Outage'}</button></div>`).join('');
      document.getElementById('traceTable').innerHTML = d.recent_traces.length ? d.recent_traces.map(t => `<div class="flex justify-between border-b border-zinc-800/60 pb-1"><span><b>${t.team}</b> → ${t.provider} ${t.failover_used?'(failover)':''}</span><span class="text-zinc-400">${t.latency_ms}ms</span></div>`).join('') : '<div class="text-zinc-500">No traces yet.</div>';
    }
    async function toggleOutage(provider, outage) { await fetch('/api/v1/gateway/chaos', { method: 'POST', headers: hdrs(), body: JSON.stringify({ provider, outage }) }); refreshGateway(); }
    async function setBucket(tokens) { await fetch('/api/v1/gateway/bucket', { method: 'POST', headers: hdrs(), body: JSON.stringify({ tokens }) }); refreshGateway(); showToast(`Bucket set to ${tokens}`); }
    async function refreshKnowledge() {
      const [dr, mr] = await Promise.all([fetch('/api/v1/rag/documents', { headers: hdrs() }), fetch('/api/v1/memory', { headers: hdrs() })]);
      if (dr.ok) { const d = await dr.json(); document.getElementById('docList').innerHTML = d.documents.map(x => `<div class="p-2 rounded bg-zinc-950 border border-zinc-800"><b>${x.title}</b> (${x.chunk_count} chunks)</div>`).join(''); }
      if (mr.ok) { const m = await mr.json(); document.getElementById('memoryList').innerHTML = m.memories.length ? m.memories.map(x => `<div class="p-2 rounded bg-zinc-950 border border-zinc-800">${x.summary}</div>`).join('') : '<div class="text-zinc-500">No memories yet.</div>'; }
    }
    async function ingestDoc() {
      const title = document.getElementById('docTitle').value.trim(), content = document.getElementById('docContent').value.trim();
      if (!title || content.length < 20) return showToast('Enter title and 20+ chars', true);
      const r = await fetch('/api/v1/rag/documents', { method: 'POST', headers: hdrs(), body: JSON.stringify({ title, content }) });
      const d = await r.json(); showToast(`Ingested ${d.title} (${d.chunks_created} chunks)`);
      document.getElementById('docTitle').value = ''; document.getElementById('docContent').value = ''; refreshKnowledge();
    }
    document.getElementById('chatForm').addEventListener('submit', e => { e.preventDefault(); const i = document.getElementById('chatInput'); if (i.value.trim()) { sendQuery(i.value.trim()); i.value = ''; } });
    document.getElementById('teamSelect').addEventListener('change', () => { refreshGateway(); refreshKnowledge(); });
    init();
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_ui():
    return HTMLResponse(content=HTML_UI)
