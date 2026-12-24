"""DeepSeek-V4 / V4.1 prompts through deepseek-recipe, plus the SGLang extensions
recipe does not model (quick instruction tasks, V4.1 integer effort)."""

from __future__ import annotations

import copy
import functools
import json
import logging
import re
from types import ModuleType
from typing import Any, Optional, Union

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

DEEPSEEK_RECIPE_INSTALL_HINT = (
    "Serving DeepSeek-V4 / V4.1 requires the `deepseek-recipe` package (DeepSeek's "
    "reference encoder and parser; wheels for Linux and macOS). Install it with "
    "`pip install deepseek-recipe`."
)

MODEL_NAMES = {"dsv4": "DeepSeek-V4-Pro", "dsv41": "DeepSeek-V4.1-Flash"}
# The checkpoint tokenizer's image token; recipe's bundled tokenizer spells it <｜image｜>.
IMAGE_TOKEN = "<｜deepseek_image｜>"
ASSISTANT_TOKEN = "<｜Assistant｜>"
THINK_START_TOKEN = "<think>"
THINK_END_TOKEN = "</think>"
TASK_TOKENS = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}
# `action` follows the generation header; the other tasks replace it.
TASKS_AFTER_HEADER = ("action",)
# V4.1 renders an integer budget as this line; recipe's "high" tier is budget 75.
BUDGET_TIER, BUDGET_TIER_VALUE = "high", 75
BUDGET_LINE = "Reasoning Effort: {budget}"

# Strict schema allowlist for SGLANG_OPT_DEEPSEEK_RECIPE_FAST_ENCODE.
# Only plain text system/developer/user/assistant turns ending with a user turn
# and without tools, tool_calls, tool_choice, response_format, assistant prefix,
# continue_final_message=True, thinking budget / reasoning_effort, task,
# reasoning_content, function/tool roles, multimodal content, or extra keys may
# use the fast path; everything else unconditionally falls back to recipe.encode().
_FAST_ENCODE_RAW_BODY_KEYS = frozenset(
    {"messages", "thinking", "continue_final_message"}
)
_FAST_ENCODE_NORMALIZED_KEYS = frozenset({"messages", "thinking", "model"})
_FAST_ENCODE_MESSAGE_KEYS = frozenset({"role", "content"})
_FAST_ENCODE_RAW_ROLES = frozenset({"system", "developer", "user", "assistant"})
_FAST_ENCODE_NORMALIZED_ROLES = frozenset({"system", "user", "assistant"})

# Diverse plain-text probes verified against deepseek_recipe.encode() once before
# enabling the fast path.
_FAST_ENCODE_VERIFY_PROBES: tuple[dict[str, Any], ...] = (
    {
        "messages": [{"role": "user", "content": "Hello, world!\nTest 123."}],
        "thinking": True,
    },
    {
        "messages": [{"role": "user", "content": ""}],
        "thinking": False,
    },
    {
        "messages": [{"role": "user", "content": ""}],
        "thinking": True,
    },
    {
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Ok"},
            {"role": "user", "content": "Next"},
        ],
        "thinking": False,
    },
    {
        "messages": [
            {"role": "user", "content": "Step 1"},
            {"role": "assistant", "content": "Done 1"},
            {"role": "user", "content": "Step 2"},
        ],
        "thinking": True,
    },
    {
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Summarize."},
            {"role": "assistant", "content": "Brief."},
            {"role": "user", "content": "Expand."},
        ],
        "thinking": True,
    },
    {
        "messages": [
            {"role": "system", "content": "Follow rules strictly."},
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B"},
            {"role": "user", "content": "C"},
        ],
        "thinking": False,
    },
    {
        "messages": [
            {"role": "developer", "content": "Internal policy."},
            {"role": "user", "content": "Check developer role."},
        ],
        "thinking": True,
        "continue_final_message": False,
    },
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    'Unicode 中文测试 🚀 tabs:\t quotes:"a\'b" '
                    'slash:\\ json:{"k":[1,2]}'
                ),
            }
        ],
        "thinking": True,
    },
    {
        "messages": [
            {"role": "system", "content": "代码评审助手"},
            {
                "role": "user",
                "content": (
                    "```python\ndef f(x):\n    return x + 1\n```\n"
                    "  leading and trailing whitespace  "
                ),
            },
        ],
        "thinking": False,
    },
)

# Negative schema probes that must ALWAYS be rejected by the admission guard.
_FAST_ENCODE_GUARD_NEGATIVE_PROBES: tuple[
    tuple[str, dict[str, Any], Optional[str], Optional[int]], ...
] = (
    (
        "tools",
        {
            "messages": [{"role": "user", "content": "weather"}],
            "thinking": True,
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        },
        None,
        None,
    ),
    (
        "tool_calls",
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "user", "content": "next"},
            ],
            "thinking": True,
        },
        None,
        None,
    ),
    (
        "tool_choice",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": True,
            "tool_choice": "auto",
        },
        None,
        None,
    ),
    (
        "response_format",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": False,
            "response_format": {"type": "json_object"},
        },
        None,
        None,
    ),
    (
        "continue_final_message",
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "partial"},
            ],
            "thinking": True,
            "continue_final_message": True,
        },
        None,
        None,
    ),
    (
        "assistant_prefix",
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "partial", "prefix": True},
            ],
            "thinking": False,
        },
        None,
        None,
    ),
    (
        "effort_budget",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": True,
        },
        None,
        50,
    ),
    (
        "reasoning_effort",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": True,
            "reasoning_effort": "high",
        },
        None,
        None,
    ),
    (
        "reasoning_content",
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": "ans",
                    "reasoning_content": "thought",
                },
                {"role": "user", "content": "next"},
            ],
            "thinking": True,
        },
        None,
        None,
    ),
    (
        "function_role",
        {
            "messages": [
                {"role": "function", "content": "result"},
                {"role": "user", "content": "next"},
            ],
            "thinking": False,
        },
        None,
        None,
    ),
    (
        "non_text_content",
        {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"}]}
            ],
            "thinking": True,
        },
        None,
        None,
    ),
    (
        "task_extension",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": True,
        },
        "query",
        None,
    ),
)


@functools.cache
def load_deepseek_recipe() -> ModuleType:
    try:
        import deepseek_recipe
    except ImportError as exc:
        raise ImportError(DEEPSEEK_RECIPE_INSTALL_HINT) from exc
    return deepseek_recipe


def parse_effort_budget(value: Union[int, float]) -> int:
    if isinstance(value, bool):
        raise ValueError("reasoning_effort must not be a boolean")
    if isinstance(value, int) and 1 <= value <= 100:
        return value
    if isinstance(value, float) and 0.0 <= value <= 0.99:
        return max(1, round(value * 100))
    raise ValueError(
        f"reasoning_effort={value!r} is outside the integer budget [1, 100] "
        "and the float range [0, 0.99]"
    )


def pre_normalize(body: dict[str, Any]) -> dict[str, Any]:
    """Rewrite an SGLang chat request body for recipe's Chat Completions adapter.

    `body` carries only what the prompt depends on: messages, thinking and, when
    set, tools, tool_choice, response_format, continue_final_message and a named
    reasoning_effort.
    """
    request = copy.deepcopy(body)
    request["thinking"] = {"type": "enabled" if request["thinking"] else "disabled"}
    # The host enforces structural_tag with its grammar.
    response_format = request.get("response_format")
    if response_format and response_format.get("type") == "structural_tag":
        del request["response_format"]
    choice = request.get("tool_choice")
    if not request.get("tools") or choice == "none":
        request.pop("tools", None)
        request.pop("tool_choice", None)
    elif choice == "required" or isinstance(choice, dict):
        # SGLang enforces the choice with its grammar, which expects the model
        # to open the calls block itself.
        request["tool_choice"] = "auto"
    messages = request["messages"]
    for message in messages:
        if message["role"] == "developer":
            message["role"] = "system"
        for call in message.get("tool_calls") or []:
            function = call["function"]
            if "arguments" in function and not isinstance(function["arguments"], str):
                function["arguments"] = json.dumps(
                    function["arguments"], ensure_ascii=False, separators=(",", ":")
                )
    continue_final = request.pop("continue_final_message", False)
    if continue_final and messages and messages[-1]["role"] == "assistant":
        messages[-1]["prefix"] = True
    return request


def _error_message(body: Any) -> str:
    try:
        return json.loads(body)["error"]["message"]
    except (TypeError, ValueError, KeyError):
        return str(body)


class DeepSeekRecipe:
    """`tokenizer` is the checkpoint's `tokenizers.Tokenizer`; recipe encodes prompts
    with its own copy of it, and the SGLang extensions splice ids from the original."""

    def __init__(self, chat_encoding_spec: str, tokenizer: Any):
        recipe = load_deepseek_recipe()
        self.model = MODEL_NAMES[chat_encoding_spec]
        self.hf_tokenizer = tokenizer
        self.special_tokens = recipe.SpecialTokens(image=IMAGE_TOKEN)
        self._options = recipe.ConversionOptions().with_special_tokens(
            self.special_tokens
        )
        if chat_encoding_spec == "dsv4":
            encoding = recipe.DeepseekV4Encoding()
            self.model_version = recipe.ModelVersion.DeepseekV4Pro
        else:
            encoding = recipe.DeepseekV41Encoding()
            self.model_version = recipe.ModelVersion.DeepseekV41Flash
        tok_str = tokenizer.to_str()
        self.tokenizer = recipe.Tokenizer.from_str(tok_str)
        self._encoding = encoding.with_special_tokens(
            self.special_tokens
        ).with_tokenizer(self.tokenizer)
        self._special_token_re = self._compile_special_token_regex(tokenizer, tok_str)
        # Lazily verified on first fast-encode call (None=unverified, True/False=result).
        self._fast_encode_verified: Optional[bool] = None
        self.fast_encode_verify_mismatches: int = 0
        self.fast_encode_hit_count: int = 0
        self.fast_encode_fallback_count: int = 0

    @staticmethod
    def _compile_special_token_regex(
        tokenizer: Any, tok_str: Optional[str] = None
    ) -> re.Pattern[str]:
        tokens: set[str] = {
            "<｜",
            "｜>",
            IMAGE_TOKEN,
            ASSISTANT_TOKEN,
            THINK_START_TOKEN,
            THINK_END_TOKEN,
            *TASK_TOKENS.values(),
        }
        # Prefer parsing serialized tokenizer JSON (`tokenizer.to_str()`), which
        # works identically on both HF tokenizers and `fastokens` shims where
        # `get_added_tokens_decoder()` may be absent.
        if isinstance(tok_str, str) and tok_str:
            try:
                tok_cfg = json.loads(tok_str)
                for entry in tok_cfg.get("added_tokens") or ():
                    if isinstance(entry, dict):
                        content = entry.get("content")
                        if isinstance(content, str) and content:
                            tokens.add(content)
            except Exception:
                pass
        get_added = getattr(tokenizer, "get_added_tokens_decoder", None)
        if callable(get_added):
            try:
                for tok in get_added().values():
                    content = getattr(tok, "content", tok)
                    if isinstance(content, str) and content:
                        tokens.add(content)
            except Exception:
                pass
        # Longest first for deterministic matching.
        ordered = sorted(tokens, key=len, reverse=True)
        return re.compile("|".join(re.escape(t) for t in ordered))

    def _body_contains_special_token(self, normalized: dict[str, Any]) -> bool:
        pattern = self._special_token_re
        stack: list[Any] = [
            normalized.get("messages"),
            normalized.get("tools"),
            normalized.get("response_format"),
            normalized.get("tool_choice"),
        ]
        while stack:
            item = stack.pop()
            if isinstance(item, str):
                if pattern.search(item) is not None:
                    return True
            elif isinstance(item, (list, tuple)):
                stack.extend(item)
            elif isinstance(item, dict):
                stack.extend(item.keys())
                stack.extend(item.values())
        return False

    @staticmethod
    def _is_fast_encode_eligible(
        body: dict[str, Any],
        normalized: dict[str, Any],
        *,
        task: Optional[str] = None,
        effort_budget: Optional[int] = None,
    ) -> bool:
        """Strict allowlist gate for the fast render+tokenize path.

        Any request containing tools, tool_calls, tool_choice, response_format,
        continue_final_message!=False, assistant prefix / trailing assistant,
        thinking budget / reasoning_effort, task, reasoning_content, function or
        tool role, non-str content, or any non-allowlisted key returns False and
        unconditionally falls back to `self._encoding.encode(...)`.
        """
        if task is not None or effort_budget is not None:
            return False
        if not isinstance(body, dict) or not isinstance(normalized, dict):
            return False
        if not set(body.keys()).issubset(_FAST_ENCODE_RAW_BODY_KEYS):
            return False
        if "messages" not in body or not isinstance(body.get("thinking"), bool):
            return False
        if (
            "continue_final_message" in body
            and body["continue_final_message"] is not False
        ):
            return False
        if not set(normalized.keys()).issubset(_FAST_ENCODE_NORMALIZED_KEYS):
            return False
        norm_thinking = normalized.get("thinking")
        if (
            not isinstance(norm_thinking, dict)
            or len(norm_thinking) != 1
            or norm_thinking.get("type") not in ("enabled", "disabled")
        ):
            return False
        raw_messages = body.get("messages")
        norm_messages = normalized.get("messages")
        if (
            not isinstance(raw_messages, (list, tuple))
            or not isinstance(norm_messages, (list, tuple))
            or not raw_messages
            or len(raw_messages) != len(norm_messages)
        ):
            return False
        for raw_msg, norm_msg in zip(raw_messages, norm_messages):
            if not isinstance(raw_msg, dict) or not isinstance(norm_msg, dict):
                return False
            if not set(raw_msg.keys()).issubset(_FAST_ENCODE_MESSAGE_KEYS):
                return False
            if not set(norm_msg.keys()).issubset(_FAST_ENCODE_MESSAGE_KEYS):
                return False
            if raw_msg.get("role") not in _FAST_ENCODE_RAW_ROLES:
                return False
            if norm_msg.get("role") not in _FAST_ENCODE_NORMALIZED_ROLES:
                return False
            if not isinstance(raw_msg.get("content"), str):
                return False
            if not isinstance(norm_msg.get("content"), str):
                return False
        # Require the conversation to end on a user turn (blocks assistant prefix
        # / continuation and degenerate non-user tails).
        if norm_messages[-1]["role"] != "user":
            return False
        return True

    def _verify_fast_encode(self, recipe: ModuleType) -> bool:
        if self._fast_encode_verified is not None:
            return self._fast_encode_verified
        mismatched_probes: list[str] = []
        try:
            # 1) Verify strict allowlist fallback guards reject all negative schemas
            # and special-token payloads.
            for name, neg_body, neg_task, neg_budget in _FAST_ENCODE_GUARD_NEGATIVE_PROBES:
                neg_norm = pre_normalize(neg_body)
                neg_norm["model"] = self.model
                if neg_budget is not None:
                    neg_norm["reasoning_effort"] = BUDGET_TIER
                if self._is_fast_encode_eligible(
                    neg_body,
                    neg_norm,
                    task=neg_task,
                    effort_budget=neg_budget,
                ):
                    mismatched_probes.append(f"guard:{name}")
            if not self._body_contains_special_token(
                {"messages": [{"role": "user", "content": f"hi {THINK_START_TOKEN}"}]}
            ):
                mismatched_probes.append("guard:special_token")

            # 2) Verify exact token-id equality across all diverse positive probes.
            for idx, raw_probe in enumerate(_FAST_ENCODE_VERIFY_PROBES):
                probe = pre_normalize(raw_probe)
                probe["model"] = self.model
                if not self._is_fast_encode_eligible(
                    raw_probe, probe, task=None, effort_budget=None
                ) or self._body_contains_special_token(probe):
                    mismatched_probes.append(f"probe_{idx}:ineligible")
                    continue
                converted = recipe.ChatCompletionRequest(probe).convert(self._options)
                rendered = self._encoding.render_conversation(converted.conversation)
                prompt = getattr(rendered, "prompt", None)
                image_sources = getattr(rendered, "image_sources", None) or ()
                if not isinstance(prompt, str) or image_sources:
                    mismatched_probes.append(f"probe_{idx}:non_text_render")
                    continue
                fast_ids = self.encode_text(prompt)
                ref_ids = self._encoding.encode(converted.conversation)
                if list(fast_ids) != list(ref_ids):
                    mismatched_probes.append(f"probe_{idx}:id_mismatch")
        except Exception as exc:
            self.fast_encode_verify_mismatches += 1
            logger.warning(
                "SGLANG_OPT_DEEPSEEK_RECIPE_FAST_ENCODE self-check failed (%s); "
                "disabling fast encode (mismatches=%d).",
                exc,
                self.fast_encode_verify_mismatches,
            )
            self._fast_encode_verified = False
            return False

        if mismatched_probes:
            self.fast_encode_verify_mismatches += len(mismatched_probes)
            logger.warning(
                "SGLANG_OPT_DEEPSEEK_RECIPE_FAST_ENCODE self-check disagreed with "
                "deepseek_recipe.encode() on %d/%d checks (%s); disabling fast encode.",
                len(mismatched_probes),
                len(_FAST_ENCODE_VERIFY_PROBES),
                ", ".join(mismatched_probes),
            )
            self._fast_encode_verified = False
            return False

        self._fast_encode_verified = True
        return True

    @classmethod
    def from_hf_tokenizer(
        cls, chat_encoding_spec: str, tokenizer: Any
    ) -> DeepSeekRecipe:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise ValueError(
                "deepseek-recipe needs the checkpoint's fast tokenizer (tokenizer.json)"
            )
        return cls(chat_encoding_spec, backend)

    def encode(
        self,
        body: dict[str, Any],
        *,
        task: Optional[str] = None,
        effort_budget: Optional[int] = None,
        image_urls: Optional[list[str]] = None,
    ) -> list[int]:
        """Prompt ids for `body` (see `pre_normalize`); a request recipe rejects
        raises ValueError. `image_urls` receives the images in placeholder order."""
        recipe = load_deepseek_recipe()
        normalized = pre_normalize(body)
        normalized["model"] = self.model
        if effort_budget is not None:
            normalized["reasoning_effort"] = BUDGET_TIER
        try:
            converted = recipe.ChatCompletionRequest(normalized).convert(self._options)
        except recipe.ConversionError as error:
            raise ValueError(_error_message(error.body)) from error
        if envs.SGLANG_OPT_DEEPSEEK_RECIPE_FAST_ENCODE.get():
            if (
                self._is_fast_encode_eligible(
                    body,
                    normalized,
                    task=task,
                    effort_budget=effort_budget,
                )
                and not self._body_contains_special_token(normalized)
                and self._verify_fast_encode(recipe)
            ):
                rendered = self._encoding.render_conversation(converted.conversation)
                image_sources = getattr(rendered, "image_sources", None) or ()
                if image_urls is not None:
                    image_urls.extend(
                        source.url or source.data_url for source in image_sources
                    )
                prompt = getattr(rendered, "prompt", None)
                if isinstance(prompt, str) and not image_sources:
                    prompt_ids = self.encode_text(prompt)
                    self.fast_encode_hit_count += 1
                else:
                    self.fast_encode_fallback_count += 1
                    prompt_ids = self._encoding.encode(converted.conversation)
            else:
                self.fast_encode_fallback_count += 1
                prompt_ids = self._encoding.encode(converted.conversation)
                if image_urls is not None:
                    rendered = self._encoding.render_conversation(
                        converted.conversation
                    )
                    image_urls.extend(
                        source.url or source.data_url
                        for source in rendered.image_sources
                    )
        else:
            prompt_ids = self._encoding.encode(converted.conversation)
            if image_urls is not None:
                rendered = self._encoding.render_conversation(converted.conversation)
                image_urls.extend(
                    source.url or source.data_url for source in rendered.image_sources
                )
        if effort_budget is not None and body["thinking"]:
            prompt_ids = self._replace_effort_budget(prompt_ids, effort_budget)
        if task is not None:
            prompt_ids = self._attach_task(prompt_ids, task, body["thinking"])
        return prompt_ids

    def parse_start(
        self,
        *,
        thinking: bool,
        task: Optional[str] = None,
        continued: Optional[dict[str, Any]] = None,
    ) -> Any:
        """Where output parsing begins after the prompt `encode` renders for these
        settings, as recipe's ThinkingInitialStage; None when the output is answer
        only. `continued` is the final assistant message the prompt continues."""
        if not thinking or (task is not None and task not in TASKS_AFTER_HEADER):
            return None
        recipe = load_deepseek_recipe()
        if continued is None:
            return recipe.ThinkingInitialStage.ReasoningStart
        if task is not None:
            # The continued prefix follows the task token.
            return recipe.ThinkingInitialStage.ContentContinuation
        body = pre_normalize(
            {
                "messages": [{"role": "user", "content": ""}, continued],
                "thinking": True,
                "continue_final_message": True,
            }
        )
        body["model"] = self.model
        try:
            converted = recipe.ChatCompletionRequest(body).convert(self._options)
        except recipe.ConversionError as error:
            raise ValueError(_error_message(error.body)) from error
        return converted.parsing_options.thinking_initial_stage

    def encode_text(self, text: str) -> list[int]:
        return self.hf_tokenizer.encode(text, add_special_tokens=False).ids

    def _replace_effort_budget(self, prompt_ids: list[int], budget: int) -> list[int]:
        # The effort line opens the prompt, so its first match is the line itself.
        rendered = self.encode_text(BUDGET_LINE.format(budget=BUDGET_TIER_VALUE))
        for start in range(len(prompt_ids) - len(rendered) + 1):
            if prompt_ids[start : start + len(rendered)] == rendered:
                end = start + len(rendered)
                return (
                    prompt_ids[:start]
                    + self.encode_text(BUDGET_LINE.format(budget=budget))
                    + prompt_ids[end:]
                )
        raise ValueError("deepseek-recipe rendered no reasoning effort line")

    def _attach_task(
        self, prompt_ids: list[int], task: str, thinking: bool
    ) -> list[int]:
        """A quick instruction task on the last user turn, as DeepSeek's checkpoint
        encoder renders it: `action` follows the generation header, other tasks
        replace it."""
        header = [
            self.hf_tokenizer.token_to_id(ASSISTANT_TOKEN),
            self.hf_tokenizer.token_to_id(
                THINK_START_TOKEN if thinking else THINK_END_TOKEN
            ),
        ]
        if prompt_ids[-len(header) :] != header:
            raise ValueError(
                "task requires the conversation to end with a user message"
            )
        task_id = self.hf_tokenizer.token_to_id(TASK_TOKENS[task])
        if task in TASKS_AFTER_HEADER:
            return prompt_ids + [task_id]
        return prompt_ids[: -len(header)] + [task_id]
