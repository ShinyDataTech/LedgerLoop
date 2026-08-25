"""LLM Harness Adapter Layer.

Defines the abstract interface for LLM inference (LLMHarness) and provides concrete
adapters including DeepSeekHarness (DSH), OllamaHarness, and MockLLMHarness.
Decouples agent orchestration from specific model providers (Adapter Pattern).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import time
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, Field, ValidationError

from core.errors import (
    LLMRequestError,
    LLMResponseError,
    StructuredOutputError,
)

logger = logging.getLogger("LoopGraph.Harness")

T = TypeVar("T", bound=BaseModel)


class Role(str, Enum):
    """Standard message roles across all LLM harnesses."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class LLMMessage(BaseModel):
    """Normalized chat message structure."""

    role: Role
    content: str
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to standard API payload dictionary."""
        data: dict[str, Any] = {"role": self.role.value, "content": self.content}
        if self.name:
            data["name"] = self.name
        return data


class TokenUsage(BaseModel):
    """Token accounting and cost calculation model."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0

    @classmethod
    def calculate_cost(
        cls,
        prompt_tokens: int,
        completion_tokens: int,
        prompt_cost_per_million: float = 0.14,
        completion_cost_per_million: float = 0.28,
    ) -> TokenUsage:
        """Calculate token usage and pricing (default rates: DeepSeek-V3 standard)."""
        cost = (prompt_tokens / 1_000_000.0) * prompt_cost_per_million + (
            completion_tokens / 1_000_000.0
        ) * completion_cost_per_million
        return cls(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost_usd=round(cost, 6),
        )


class LLMResponse(BaseModel):
    """Standardized response container across all LLM harnesses."""

    content: str
    model: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    finish_reason: str = "stop"
    raw_response: dict[str, Any] | None = None


class LLMHarness(ABC):
    """Abstract Base Class defining the contract for all LLM providers.

    Guarantees harness neutrality and eliminates vendor lock-in across the system.
    """

    @abstractmethod
    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a raw text/chat completion."""
        pass

    @abstractmethod
    async def generate_structured(
        self,
        messages: list[LLMMessage],
        response_model: type[T],
        temperature: float | None = None,
        **kwargs: Any,
    ) -> tuple[T, LLMResponse]:
        """Generate structured output validated against a Pydantic schema."""
        pass

    @abstractmethod
    async def health_check(self) -> bool:
        """Verify provider availability and connectivity."""
        pass


class DeepSeekHarness(LLMHarness):
    """DeepSeek Harness (DSH) Adapter.

    Supports DeepSeek-V3 / DeepSeek-R1 inference via OpenAI-compatible endpoints.
    Features robust retry logic with exponential backoff and jitter, token tracking,
    and an explicit synthetic simulation mode when DEEPSEEK_API_KEY is not set.

    Live requests that keep failing raise LLMRequestError. Substituting synthetic
    output after a live failure is opt-in via fallback_to_simulation, because silently
    recording mock completions as real inference corrupts the audit trail.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        temperature: float = 0.7,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        mock_mode: bool = False,
        fallback_to_simulation: bool = False,
    ) -> None:
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.default_temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.mock_mode = mock_mode or (not bool(self.api_key))
        self.fallback_to_simulation = fallback_to_simulation

        if self.mock_mode and not mock_mode and not self.api_key:
            logger.info(
                "No DEEPSEEK_API_KEY detected. DeepSeekHarness operating in High-Fidelity Synthetic Simulation Mode."
            )

    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Execute text completion via DeepSeek API or mock simulation."""
        temp = self.default_temperature if temperature is None else temperature
        start_time = time.perf_counter()

        if self.mock_mode:
            return await self._simulate_deepseek_generation(messages, temp, start_time)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": temp,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        url = f"{self.base_url}/chat/completions"

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    resp = await client.post(url, json=payload, headers=headers)
                    if resp.status_code == 200:
                        return self._parse_completion(resp, start_time)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        last_error = LLMRequestError(
                            f"DeepSeek API returned retryable HTTP {resp.status_code}: {resp.text[:500]}"
                        )
                        backoff = (2**attempt) + random.uniform(0.1, 0.5)
                        logger.warning(
                            f"DeepSeek API HTTP {resp.status_code}. Retrying in {backoff:.2f}s (attempt {attempt + 1}/{self.max_retries})"
                        )
                        await asyncio.sleep(backoff)
                        continue
                    raise LLMRequestError(
                        f"DeepSeek API returned HTTP {resp.status_code}: {resp.text[:500]}"
                    )
            except httpx.RequestError as exc:
                last_error = exc
                backoff = (2**attempt) + random.uniform(0.1, 0.5)
                logger.warning(
                    f"Network error communicating with DeepSeek: {exc}. Retrying in {backoff:.2f}s..."
                )
                await asyncio.sleep(backoff)

        if self.fallback_to_simulation:
            logger.error(
                f"DeepSeek API call failed after {self.max_retries} attempts: {last_error}. "
                "Falling back to simulation (fallback_to_simulation=True)."
            )
            return await self._simulate_deepseek_generation(messages, temp, start_time)

        raise LLMRequestError(
            f"DeepSeek API call failed after {self.max_retries} attempts."
        ) from last_error

    def _parse_completion(self, resp: httpx.Response, start_time: float) -> LLMResponse:
        """Decode a 200 OK chat completion payload, surfacing malformed responses."""
        try:
            data = resp.json()
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError(
                f"Malformed DeepSeek completion payload: {exc}. Body: {resp.text[:500]}"
            ) from exc

        usage_raw = data.get("usage") or {}
        usage = TokenUsage.calculate_cost(
            prompt_tokens=usage_raw.get("prompt_tokens", 0),
            completion_tokens=usage_raw.get("completion_tokens", 0),
        )
        return LLMResponse(
            content=content,
            model=data.get("model", self.model),
            usage=usage,
            latency_ms=(time.perf_counter() - start_time) * 1000.0,
            finish_reason=choice.get("finish_reason", "stop"),
            raw_response=data,
        )

    async def generate_structured(
        self,
        messages: list[LLMMessage],
        response_model: type[T],
        temperature: float | None = None,
        **kwargs: Any,
    ) -> tuple[T, LLMResponse]:
        """Generate structured output conforming to a Pydantic model with schema enforcement."""
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        system_instruction = (
            f"\nYou must return ONLY a single valid JSON object strictly conforming to this JSON Schema:\n"
            f"```json\n{schema_json}\n```\n"
            f"Do not include any preamble, commentary, or markdown outside the JSON structure."
        )

        augmented_messages = list(messages)
        if augmented_messages and augmented_messages[0].role == Role.SYSTEM:
            augmented_messages[0] = LLMMessage(
                role=Role.SYSTEM,
                content=augmented_messages[0].content + system_instruction,
            )
        else:
            augmented_messages.insert(
                0, LLMMessage(role=Role.SYSTEM, content=system_instruction)
            )

        response = await self.generate(
            augmented_messages, temperature=temperature, **kwargs
        )
        cleaned_json_str = self._extract_json_substring(response.content)

        try:
            parsed_data = json.loads(cleaned_json_str)
            validated_obj = response_model.model_validate(parsed_data)
            return validated_obj, response
        except (ValueError, ValidationError) as err:
            logger.warning(
                f"Failed to parse LLM structured output directly: {err}. Attempting sanitization."
            )
            salvaged = self._salvage_schema_instance(response_model, response.content)
            if salvaged is None:
                raise StructuredOutputError(
                    f"Could not parse LLM output into {response_model.__name__}: {err}. "
                    f"Raw content: {response.content[:500]}"
                ) from err
            return salvaged, response

    async def health_check(self) -> bool:
        """Check DeepSeek API connection or simulation readiness."""
        if self.mock_mode:
            return True
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                res = await client.get(
                    f"{self.base_url}/models",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
                return res.status_code == 200
        except httpx.HTTPError as exc:
            logger.warning(f"DeepSeek health check failed: {exc}")
            return False

    def _extract_json_substring(self, text: str) -> str:
        """Strip markdown code block fences and isolate JSON payload."""
        text = text.strip()
        if "```json" in text:
            start = text.find("```json") + 7
            end = text.find("```", start)
            if end != -1:
                return text[start:end].strip()
            return text[start:].strip()
        elif "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            if end != -1:
                return text[start:end].strip()
            return text[start:].strip()
        return text

    def _salvage_schema_instance(
        self, model_cls: type[T], raw_text: str
    ) -> T | None:
        """Re-parse the outermost JSON object of a malformed response.

        Returns None when no valid instance can be recovered, so the caller raises
        instead of fabricating an unvalidated placeholder object.
        """
        left = raw_text.find("{")
        right = raw_text.rfind("}")
        if left == -1 or right <= left:
            return None
        try:
            return model_cls.model_validate_json(raw_text[left : right + 1])
        except (ValueError, ValidationError) as exc:
            logger.warning(f"Salvage parse into {model_cls.__name__} failed: {exc}")
            return None

    async def _simulate_deepseek_generation(
        self, messages: list[LLMMessage], temperature: float, start_time: float
    ) -> LLMResponse:
        """High-fidelity contextual simulation for RSI strategy self-improvement demo & offline tests."""
        await asyncio.sleep(random.uniform(0.05, 0.15))
        last_msg = messages[-1].content.lower() if messages else ""
        system_msg = messages[0].content.lower() if messages else ""

        # Check in priority order: Code Generation -> Self Improvement -> Planning -> Verification
        if (
            "codeschema" in system_msg
            or "algorithmic trading software engineer" in system_msg
            or "generate production python" in last_msg
        ):
            if (
                "1.1.0" in last_msg
                or "enhanced" in last_msg
                or "volatility" in last_msg
                or "2026.08-rsi-v1.1" in last_msg
            ):
                code_str = (
                    "import pandas as pd\n"
                    "import numpy as np\n\n"
                    "class EnhancedRSITradingStrategy:\n"
                    "    \"\"\"Production-grade Volatility-Filtered RSI Quantitative Strategy (v1.1.0).\"\"\"\n"
                    "    def __init__(self, rsi_period: int = 14, atr_period: int = 14, ema_trend_period: int = 200):\n"
                    "        self.rsi_period = rsi_period\n"
                    "        self.atr_period = atr_period\n"
                    "        self.ema_trend_period = ema_trend_period\n"
                    "        self.version = '1.1.0-promoted'\n\n"
                    "    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:\n"
                    "        data = df.copy()\n"
                    "        # RSI Calculation\n"
                    "        delta = data['close'].diff()\n"
                    "        gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_period).mean()\n"
                    "        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()\n"
                    "        rs = gain / (loss + 1e-9)\n"
                    "        data['rsi'] = 100 - (100 / (1 + rs))\n"
                    "        # ATR Calculation\n"
                    "        high_low = data['high'] - data['low']\n"
                    "        high_close = (data['high'] - data['close'].shift()).abs()\n"
                    "        low_close = (data['low'] - data['close'].shift()).abs()\n"
                    "        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)\n"
                    "        data['atr'] = tr.rolling(window=self.atr_period).mean()\n"
                    "        # Macro Trend Filter\n"
                    "        data['ema_200'] = data['close'].ewm(span=self.ema_trend_period, adjust=False).mean()\n"
                    "        return data\n\n"
                    "    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:\n"
                    "        data = self.calculate_indicators(df)\n"
                    "        data['lower_band'] = 30.0\n"
                    "        data['upper_band'] = 70.0\n"
                    "        data['signal'] = 0\n"
                    "        long_cond = (data['rsi'] < data['lower_band']) & (data['close'] > data['ema_200'])\n"
                    "        data.loc[long_cond, 'signal'] = 1\n"
                    "        exit_cond = data['rsi'] > data['upper_band']\n"
                    "        data.loc[exit_cond, 'signal'] = -1\n"
                    "        return data\n"
                )
            else:
                code_str = (
                    "import pandas as pd\n"
                    "import numpy as np\n\n"
                    "class RSITradingStrategy:\n"
                    "    \"\"\"Baseline RSI Trading Strategy (v1.0.0).\"\"\"\n"
                    "    def __init__(self, rsi_period: int = 14, overbought: float = 70.0, oversold: float = 30.0):\n"
                    "        self.rsi_period = rsi_period\n"
                    "        self.overbought = overbought\n"
                    "        self.oversold = oversold\n"
                    "        self.version = '1.0.0'\n\n"
                    "    def calculate_rsi(self, series: pd.Series) -> pd.Series:\n"
                    "        delta = series.diff()\n"
                    "        gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_period).mean()\n"
                    "        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()\n"
                    "        rs = gain / (loss + 1e-9)\n"
                    "        return 100 - (100 / (1 + rs))\n\n"
                    "    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:\n"
                    "        data = df.copy()\n"
                    "        data['rsi'] = self.calculate_rsi(data['close'])\n"
                    "        data['signal'] = 0\n"
                    "        data.loc[data['rsi'] < self.oversold, 'signal'] = 1\n"
                    "        data.loc[data['rsi'] > self.overbought, 'signal'] = -1\n"
                    "        return data\n"
                )
            content = json.dumps(
                {
                    "code": code_str,
                    "language": "python",
                    "dependencies": ["pandas", "numpy"],
                    "entrypoint_class": "EnhancedRSITradingStrategy"
                    if (
                        "1.1.0" in last_msg
                        or "enhanced" in last_msg
                        or "2026.08-rsi-v1.1" in last_msg
                    )
                    else "RSITradingStrategy",
                },
                indent=2,
            )
        elif (
            "recursive self-improvement" in system_msg
            or "prior strategy" in last_msg
            or "human critique" in last_msg
            or "self-improve" in last_msg
        ):
            content = json.dumps(
                {
                    "strategy_name": "Enhanced-Adaptive-RSI-Volatility-Filtered",
                    "version": "1.1.0",
                    "hypothesis": "Upgraded RSI mean-reversion integrating dynamic ATR volatility bands and Regime-Aware position sizing to eliminate false breakouts in trending markets.",
                    "entry_rules": [
                        "RSI(14) crosses below Lower Dynamic Threshold (30 - 0.5 * ATR_Ratio)",
                        "Close > 200 EMA (Trend Confirmation)",
                        "MACD histogram turning upwards",
                    ],
                    "exit_rules": [
                        "RSI(14) crosses above 70 or SMA(20)",
                        "Dynamic ATR-based Trailing Stop: 1.8 * ATR(14)",
                        "Time-based stop: Exit if no momentum after 24 candles",
                    ],
                    "risk_management": {
                        "max_drawdown_limit": "3.5%",
                        "position_sizing_pct": "1.5% Volatility-Weighted",
                        "max_concurrent_trades": 2,
                    },
                },
                indent=2,
            )
        elif (
            "strategyplanschema" in system_msg
            or "quantitative strategist" in system_msg
            or "plan" in last_msg
            or "hypothesis" in last_msg
        ):
            content = json.dumps(
                {
                    "strategy_name": "Adaptive-RSI-Mean-Reversion",
                    "version": "1.0.0",
                    "hypothesis": "Asset prices experiencing extreme RSI divergence with ATR expansion exhibit mean-reverting behavior with high statistical edge.",
                    "entry_rules": [
                        "RSI(14) < 30 on 1H timeframe (Oversold condition)",
                        "Price is within 2 standard deviations of 50 SMA",
                        "Volume exceeds 20-period volume SMA by 1.2x",
                    ],
                    "exit_rules": [
                        "RSI(14) cross above 65",
                        "Fixed stop-loss at 2.0% below entry price",
                        "Trailing stop-loss activated once profit reaches 1.5R",
                    ],
                    "risk_management": {
                        "max_drawdown_limit": "5.0%",
                        "position_sizing_pct": "2.0%",
                        "max_concurrent_trades": 3,
                    },
                },
                indent=2,
            )
        elif "verify" in last_msg or "test" in last_msg or "validation" in last_msg:
            content = json.dumps(
                {
                    "passed": True,
                    "syntax_valid": True,
                    "simulated_sharpe_ratio": 2.14,
                    "simulated_max_drawdown": "3.2%",
                    "win_rate": "64.8%",
                    "diagnostics": "Static AST parsing passed with zero errors. Backtest execution simulation completed over 5,000 synthetic candles without memory leaks or look-ahead bias.",
                },
                indent=2,
            )
        else:
            content = json.dumps(
                {
                    "status": "success",
                    "message": "Processed successfully by DeepSeek Synthetic Engine",
                }
            )

        prompt_toks = sum(len(m.content.split()) for m in messages) * 2 + 30
        comp_toks = len(content.split()) * 2
        usage = TokenUsage.calculate_cost(prompt_toks, comp_toks)
        latency = (time.perf_counter() - start_time) * 1000.0

        return LLMResponse(
            content=content,
            model=f"{self.model}-simulated",
            usage=usage,
            latency_ms=round(latency, 2),
            finish_reason="stop",
            raw_response={"simulated": True, "provider": "DeepSeek"},
        )


class OllamaHarness(LLMHarness):
    """Local Ollama Adapter (e.g., Llama 3, DeepSeek-R1-Distill-Qwen on local hardware)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "deepseek-r1:8b",
        timeout_seconds: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        start_time = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_dict() for m in messages],
            "stream": False,
        }
        if temperature is not None:
            payload["options"] = {"temperature": temperature}

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMRequestError(
                f"Ollama request to {self.base_url}/api/chat failed: {exc}"
            ) from exc

        try:
            data = resp.json()
            content = data["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMResponseError(
                f"Malformed Ollama completion payload: {exc}. Body: {resp.text[:500]}"
            ) from exc

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        usage = TokenUsage(
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            total_tokens=data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
            estimated_cost_usd=0.0,
        )
        return LLMResponse(
            content=content,
            model=self.model,
            usage=usage,
            latency_ms=latency_ms,
            raw_response=data,
        )

    async def generate_structured(
        self,
        messages: list[LLMMessage],
        response_model: type[T],
        temperature: float | None = None,
        **kwargs: Any,
    ) -> tuple[T, LLMResponse]:
        schema_json = json.dumps(response_model.model_json_schema())
        augmented_messages = [
            LLMMessage(
                role=Role.SYSTEM,
                content=f"Respond strictly in JSON matching schema: {schema_json}",
            ),
            *messages,
        ]
        resp = await self.generate(augmented_messages, temperature=temperature, **kwargs)
        try:
            parsed = json.loads(resp.content)
            return response_model.model_validate(parsed), resp
        except (ValueError, ValidationError) as exc:
            raise StructuredOutputError(
                f"Could not parse Ollama output into {response_model.__name__}: {exc}. "
                f"Raw content: {resp.content[:500]}"
            ) from exc

    async def health_check(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                res = await client.get(f"{self.base_url}/api/tags")
                return res.status_code == 200
        except httpx.HTTPError as exc:
            logger.warning(f"Ollama health check failed: {exc}")
            return False


class MockLLMHarness(LLMHarness):
    """Programmable Mock Harness for unit testing deterministic edge cases."""

    def __init__(self, programmed_responses: list[str] | None = None) -> None:
        self.responses = programmed_responses or []
        self.call_history: list[list[LLMMessage]] = []

    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.call_history.append(messages)
        content = self.responses.pop(0) if self.responses else '{"status": "ok"}'
        return LLMResponse(
            content=content,
            model="mock-v1",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
            latency_ms=1.5,
        )

    async def generate_structured(
        self,
        messages: list[LLMMessage],
        response_model: type[T],
        temperature: float | None = None,
        **kwargs: Any,
    ) -> tuple[T, LLMResponse]:
        resp = await self.generate(messages, temperature=temperature, **kwargs)
        try:
            data = json.loads(resp.content)
            return response_model.model_validate(data), resp
        except (ValueError, ValidationError) as exc:
            raise StructuredOutputError(
                f"Programmed mock response is not valid {response_model.__name__}: {exc}. "
                f"Raw content: {resp.content[:500]}"
            ) from exc

    async def health_check(self) -> bool:
        return True
