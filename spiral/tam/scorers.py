"""Scorers for TAM transferability and evolution evaluation."""

from __future__ import annotations

import json
import logging
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from string import Template
from typing import Any, Dict, Iterable, List, Optional
import re

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency
    OpenAI = None  # type: ignore

from .types import TrajectoryRecord, TrajectoryTurn

LOGGER = logging.getLogger(__name__)
_ENV_LOADED = False


def _ensure_openai_env_loaded() -> None:
    """Load OpenAI credentials from .env if present."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())
    _ENV_LOADED = True


@dataclass
class ScoreResult:
    """Stores final score and raw dimensions."""

    value: float
    raw_scores: Dict[str, float]
    explanation: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseScorer:
    """Base scorer with LRU cache and common utilities."""

    def __init__(self, cache_size: int = 1024) -> None:
        self.cache_size = cache_size
        self._cache: OrderedDict[str, ScoreResult] = OrderedDict()

    def score(self, records: Iterable[TrajectoryRecord]) -> Dict[str, ScoreResult]:
        results: Dict[str, ScoreResult] = {}
        for record in records:
            cache_key = self._cache_key(record)
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                results[record.trajectory_id] = cached
                continue

            computed = self._score_record(record)
            self._cache[cache_key] = computed
            self._cache.move_to_end(cache_key)
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
            results[record.trajectory_id] = computed
        return results

    def _score_record(self, record: TrajectoryRecord) -> ScoreResult:
        raise NotImplementedError

    @staticmethod
    def _cache_key(record: TrajectoryRecord) -> str:
        parts = [
            record.game_uuid,
            record.trajectory_id,
            record.env_id,
            str(record.final_reward),
            "".join(turn.response for turn in record.turns if turn is not None),
        ]
        joined = "|".join(parts)
        return sha256(joined.encode("utf-8")).hexdigest()

    @staticmethod
    def _format_trajectory(record: TrajectoryRecord) -> str:
        lines: List[str] = []
        for idx, turn in enumerate(record.turns):
            if turn is None:
                continue
            info = turn.info or {}
            player_id = info.get("actor/player_id", record.player_id)
            lines.append(f"Turn {idx + 1} (Player {player_id}):")
            lines.append(f"<think>{turn.response}</think>")
            action = info.get("actor/action") or info.get("actor/action_raw")
            if not action:
                LOGGER.info(
                    "Trajectory %s missing action info at turn %d; defaulting to [ACTION]",
                    record.trajectory_id,
                    idx,
                )
                action = "[ACTION]"
            lines.append(f"<answer>{action}</answer>\n")
        return "\n".join(lines)


class StubBackendMixin:
    """Mixin providing stub scoring helpers."""

    def _stub_transfer_scores(self) -> ScoreResult:
        raw = {
            "abstraction_level": 1.0,
            "structural_clarity": 1.0,
            "principle_based": 1.0,
        }
        return ScoreResult(value=1.0, raw_scores=raw, explanation="stub", metadata={})

    def _stub_evolution_scores(self) -> ScoreResult:
        raw = {
            "reasoning_deepening": 0.0,
            "strategy_adaptation": 0.0,
            "logical_coherence": 0.0,
        }
        return ScoreResult(value=0.0, raw_scores=raw, explanation="stub", metadata={})


class TransferabilityScorer(BaseScorer, StubBackendMixin):
    """Scores φ based on trajectory text."""

    PROMPT_TEMPLATE = Template(
        """
        你是一个专业的推理可迁移性评估专家。你的任务是评估一段游戏推理是否具有可迁移性（即能否应用到数学、代码等其他领域）。

        ## 背景知识

        **可迁移的推理**：使用抽象概念、结构化框架、一般性原则，可以应用到其他领域
        - 例如："枚举所有情况 → 计算每个的期望收益 → 选择最优"（可用于任何决策问题）

        **不可迁移的推理**：依赖游戏特定术语、经验记忆、具体模式，只在当前游戏有效
        - 例如："King通常赢，所以bet"（只在Poker有效）

        ## 游戏轨迹

        游戏名称: $game_name

        $trajectory_text

        ## 评分标准

        请从以下三个维度评估推理的可迁移性，每个维度给出0到1的分数：

        ### 维度1: 抽象程度 (Abstraction Level)

        **评估问题**: 推理使用的是抽象概念还是具体游戏术语？

        - **1.0分 (高抽象)**: 使用领域无关的抽象概念
        * ✓ "计算期望值" "枚举可能性" "优化目标函数"
        * ✓ "假设空间" "概率分布" "因果关系"
        * 这些概念可以应用到数学、代码、决策等任何领域

        - **0.5分 (中等)**: 混合使用抽象概念和游戏术语
        * "King的概率是1/2，所以期望收益..." (有抽象也有具体)

        - **0.0分 (低抽象)**: 完全依赖游戏特定术语
        * ✗ "King比Queen大" "中心位置很重要" "bet通常意味着好牌"
        * 这些只在特定游戏有意义

        ### 维度2: 结构化程度 (Structural Clarity)

        **评估问题**: 推理是否使用了明确的、可复用的推理框架？

        - **1.0分 (高结构化)**: 使用清晰的推理框架
        * ✓ **Case-by-case分析**: "情况1: ...，情况2: ...，综合判断..."
        * ✓ **期望值计算**: "选项A的EV = P1*V1 + P2*V2, 选项B的EV = ..."
        * ✓ **If-Then推理链**: "如果X则Y，因为Y所以Z，因此..."
        * 这些框架可以应用到任何问题

        - **0.5分 (中等)**: 有一定结构但不完整
        * "我考虑了几种情况..." (有枚举意识但不系统)

        - **0.0分 (低结构化)**: 无结构，随意陈述
        * ✗ "我觉得这么做好" "根据经验..." "这个位置不错"
        * 没有可复用的推理框架

        ### 维度3: 原则导向 (Principle-based Reasoning)

        **评估问题**: 推理基于一般性原则还是游戏特定经验？

        - **1.0分 (强原则导向)**: 明确引用一般性原则
        * ✓ "根据贝叶斯定理更新概率"
        * ✓ "为了最大化期望收益"
        * ✓ "通过归纳法，当n=k时..."
        * 这些原则是跨领域的

        - **0.5分 (中等)**: 隐含使用原则但未明确
        * "我需要平衡风险和收益" (有决策原则意识)

        - **0.0分 (经验导向)**: 完全基于游戏经验或记忆
        * ✗ "这个局面我见过" "通常这么下会赢" "对手一般会..."
        * 依赖特定模式记忆

        ## 特殊情况

        - **空推理**: φ = 0.0（无推理，不可能迁移）
        - **极短推理** (<15 tokens): φ ≤ 0.2（太简单，难以迁移）
        - **纯数学推理**: φ = 1.0（已经是目标领域的推理形式）

        ## 评分原则

        **关键判断**: 如果把这段推理中的游戏术语替换为变量（如"King"→"选项A"），推理逻辑是否仍然成立且有意义？

        - 如果**是**，说明推理是抽象和可迁移的 → 高分
        - 如果**否**，说明推理依赖游戏特定语义 → 低分

        ## 输出格式

        请严格按照以下JSON格式输出（不要添加任何其他文字）：

        ```json
        {
        "abstraction_level": <0到1之间的浮点数>,
        "structural_clarity": <0到1之间的浮点数>,
        "principle_based": <0到1之间的浮点数>,
        "explanation": "<简短解释评分理由，50-100字>",
        "key_transferable_patterns": ["<识别出的可迁移模式1>", "<模式2>"]
        }
        ```
        """
    )

    def __init__(
        self,
        weights: Dict[str, float],
        backend: str = "openai",
        cache_size: int = 1024,
        openai_client: Optional[Any] = None,
    ) -> None:
        super().__init__(cache_size=cache_size)
        self.weights = weights
        self.backend = backend
        self._openai_client = openai_client

    def _score_record(self, record: TrajectoryRecord) -> ScoreResult:
        if self.backend == "stub":
            return self._stub_transfer_scores()

        response = self._call_openai(record, is_transfer=True)
        return self._parse_transfer_response(response)

    def _call_openai(self, record: TrajectoryRecord, is_transfer: bool) -> str:
        client = self._openai_client
        if client is None:
            _ensure_openai_env_loaded()
            if OpenAI is None:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "openai package is required for TAM scoring backend 'openai'"
                )
            client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=os.environ.get("OPENROUTER_API_KEY"),
            )
            # client = OpenAI(
            #     base_url="https://api.openai.com/v1",
            #     api_key=os.environ.get("OPENAI_API_KEY"),
            # )
            # client.base_url=os.environ.get("OPENAI_API_BASE") 

        prompt = self.PROMPT_TEMPLATE.substitute(
            game_name=record.env_id, trajectory_text=self._format_trajectory(record)
        )
        LOGGER.info("TAM Transfer prompt:\n%s", prompt)
        response = client.chat.completions.create(
            model=self._select_model(record, is_transfer=is_transfer),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        response_text = _extract_chat_text(response)
        LOGGER.info("TAM Transfer raw response:\n%s", response_text)
        trace_path = os.environ.get("TAM_PROMPT_TRACE")
        if trace_path:
            with open(trace_path, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "type": "transfer",
                            "trajectory_id": record.trajectory_id,
                            "player_id": record.player_id,
                            "env_id": record.env_id,
                            "prompt": prompt,
                            "response": response_text,
                        },
                        ensure_ascii=False,
                    )
                )
                f.write("\n")
        return response_text

    def _select_model(self, record: TrajectoryRecord, is_transfer: bool) -> str:
        return "deepseek/deepseek-chat-v3.1"    
        # return "deepseek-v3.1"

    def _parse_transfer_response(self, response_text: str) -> ScoreResult:
        raw = _safe_json_loads(response_text)
        scores = {
            "abstraction_level": float(raw.get("abstraction_level", 0.0)),
            "structural_clarity": float(raw.get("structural_clarity", 0.0)),
            "principle_based": float(raw.get("principle_based", 0.0)),
        }
        explanation = raw.get("explanation", "")
        patterns = raw.get("key_transferable_patterns", [])
        value = sum(scores[k] * self.weights.get(k, 0.0) for k in scores)
        value = min(max(value, 0.0), 1.0)
        return ScoreResult(
            value=value,
            raw_scores=scores,
            explanation=explanation,
            metadata={"key_transferable_patterns": patterns},
        )


class EvolutionScorer(BaseScorer, StubBackendMixin):
    """Scores ψ based on reasoning evolution quality."""

    PROMPT_TEMPLATE = Template(
        """
        你是一个专业的推理分析专家。你的任务是评估一个游戏轨迹中推理的演化质量。

        ## 游戏轨迹

        游戏名称: $game_name

        $trajectory_text

        ## 评分标准

        请从以下三个维度评估推理演化质量，每个维度给出-1到+1的分数：

        ### 维度1: 推理深化 (Reasoning Deepening)
        - **+1分**: 推理从简单陈述逐步深化到复杂分析，展现出多层次思考
        * 例如："控制中心" → "分析对手威胁" → "构建双线进攻"
        - **0分**: 推理保持在相似的复杂度水平，无明显深化或简化
        * 例如：每回合都是简单的动作描述
        - **-1分**: 推理退化，从复杂分析退回到简单陈述，或完全放弃推理
        * 例如：开始有详细分析，后来只有"我下这里"

        ### 维度2: 策略适应 (Strategy Adaptation)
        - **+1分**: 明确根据对手行为或游戏状态调整策略，展现适应性
        * 例如："对手占据了角落，我需要改变计划..."
        - **0分**: 策略相对固定，没有明显的适应性调整
        * 例如：执行预定计划，不考虑对手动作
        - **-1分**: 策略混乱或自相矛盾，缺乏适应对手的合理调整
        * 例如："我要进攻" → "我要防守" → "我要进攻"（无理由切换）

        ### 维度3: 逻辑连贯性 (Logical Coherence)
        - **+1分**: 前后推理保持因果关系，每步都基于前一步的结论
        * 例如："因为X，所以我做Y" → "Y的结果是Z，因此下一步..."
        - **0分**: 推理独立但不矛盾，各回合之间联系较弱
        * 例如：每回合都有推理，但不引用之前的分析
        - **-1分**: 推理前后矛盾，或完全脱离游戏上下文
        * 例如：前面说"必须防守"，后面又说"当时应该进攻"

        ## 特殊情况

        - 如果轨迹只有1-2个回合，默认给0分（无法评估演化）
        - 如果推理部分为空（如<think></think>），给-1分（推理崩溃）
        - 如果推理长度极短（<20 tokens per turn），倾向于负分

        ## 输出格式

        请严格按照以下JSON格式输出（不要添加任何其他文字）：

        ```json
        {
        "reasoning_deepening": <-1到+1之间的浮点数>,
        "strategy_adaptation": <-1到+1之间的浮点数>,
        "logical_coherence": <-1到+1之间的浮点数>,
        "explanation": "<简短解释你的评分理由，50-100字>"
        }
        ```
        """
    )

    def __init__(
        self,
        weights: Dict[str, float],
        backend: str = "openai",
        cache_size: int = 1024,
        openai_client: Optional[Any] = None,
    ) -> None:
        super().__init__(cache_size=cache_size)
        self.weights = weights
        self.backend = backend
        self._openai_client = openai_client

    def _score_record(self, record: TrajectoryRecord) -> ScoreResult:
        if self.backend == "stub":
            return self._stub_evolution_scores()

        response = self._call_openai(record, is_transfer=False)
        return self._parse_evolution_response(response)

    def _call_openai(self, record: TrajectoryRecord, is_transfer: bool) -> str:
        client = self._openai_client
        if client is None:
            _ensure_openai_env_loaded()
            if OpenAI is None:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "openai package is required for TAM scoring backend 'openai'"
                )
            client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=os.environ.get("OPENROUTER_API_KEY"),
            )
            # client = OpenAI(
            #     base_url="https://api.openai.com/v1",
            #     api_key=os.environ.get("OPENAI_API_KEY"),
            # )
            # client.base_url=os.environ.get("OPENAI_API_BASE") 

        prompt = self.PROMPT_TEMPLATE.substitute(
            game_name=record.env_id, trajectory_text=self._format_trajectory(record)
        )
        response = client.chat.completions.create(
            model=self._select_model(record, is_transfer=is_transfer),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        response_text = _extract_chat_text(response)
        LOGGER.info("TAM Evolution raw response:\n%s", response_text)
        trace_path = os.environ.get("TAM_PROMPT_TRACE")
        if trace_path:
            with open(trace_path, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "type": "evolution",
                            "trajectory_id": record.trajectory_id,
                            "player_id": record.player_id,
                            "env_id": record.env_id,
                            "prompt": prompt,
                            "response": response_text,
                        },
                        ensure_ascii=False,
                    )
                )
                f.write("\n")
        return response_text

    def _select_model(self, record: TrajectoryRecord, is_transfer: bool) -> str:
        return "deepseek/deepseek-chat-v3.1"    
        # return "deepseek-v3.1"
    
    def _parse_evolution_response(self, response_text: str) -> ScoreResult:
        raw = _safe_json_loads(response_text)
        scores = {
            "reasoning_deepening": float(raw.get("reasoning_deepening", 0.0)),
            "strategy_adaptation": float(raw.get("strategy_adaptation", 0.0)),
            "logical_coherence": float(raw.get("logical_coherence", 0.0)),
        }
        explanation = raw.get("explanation", "")
        value = sum(scores[k] * self.weights.get(k, 0.0) for k in scores)
        value = max(min(value, 1.0), -1.0)
        return ScoreResult(
            value=value,
            raw_scores=scores,
            explanation=explanation,
            metadata={},
        )


def _safe_json_loads(text: str) -> Dict[str, Any]:
    """Parse JSON, handling fenced code blocks."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        fence_match = re.match(r"^```(?:\s*[a-zA-Z0-9_-]+)?\s*(.*?)\s*```$", cleaned, re.DOTALL)
        if fence_match:
            cleaned = fence_match.group(1).strip()
        else:
            cleaned = cleaned.strip("`\n")
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:  # pragma: no cover - network dependent
        LOGGER.warning(
            "Failed to parse scorer JSON: %s | snippet=%r",
            exc,
            cleaned[:200],
        )
        return {}


def _extract_chat_text(response: Any) -> str:
    """Extract text from OpenAI chat completions."""
    try:
        return response.choices[0].message.content  # type: ignore[index]
    except Exception:  # pragma: no cover - depends on SDK version
        return ""
