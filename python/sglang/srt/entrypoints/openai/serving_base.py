from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import threading
import uuid
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, List, Optional, Tuple, Union

import orjson
from fastapi import HTTPException, Request
from fastapi.responses import ORJSONResponse, StreamingResponse

from sglang.srt.entrypoints.openai.encoding_dsv32 import DS32EncodingError
from sglang.srt.entrypoints.openai.protocol import ErrorResponse, OpenAIServingRequest
from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
from sglang.srt.observability.req_time_stats import monotonic_time
from sglang.srt.runtime_context import get_observability
from sglang.srt.server_args import ServerArgs

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__name__)

_DEFAULT_CONVERT_WORKERS = 8
_MAX_CONVERT_WORKERS = 64
_CONVERT_EXECUTOR_LOCK = threading.Lock()
_CONVERT_EXECUTOR: Optional[ThreadPoolExecutor] = None


def _resolve_convert_workers() -> int:
    raw = os.environ.get("SGLANG_OPENAI_CONVERT_WORKERS", "").strip()
    if not raw:
        return _DEFAULT_CONVERT_WORKERS
    try:
        parsed = int(raw)
    except ValueError:
        logger.warning(
            "Invalid SGLANG_OPENAI_CONVERT_WORKERS=%r; using default %d.",
            raw,
            _DEFAULT_CONVERT_WORKERS,
        )
        return _DEFAULT_CONVERT_WORKERS
    if parsed < 1:
        return 1
    return min(parsed, _MAX_CONVERT_WORKERS)


def _prewarm_executor(executor: ThreadPoolExecutor, workers: int) -> None:
    if workers <= 1:
        try:
            executor.submit(lambda: None).result(timeout=1.0)
        except Exception:
            pass
        return
    barrier = threading.Barrier(workers)

    def _touch() -> None:
        try:
            barrier.wait(timeout=1.0)
        except Exception:
            pass

    futures = [executor.submit(_touch) for _ in range(workers)]
    for fut in futures:
        try:
            fut.result(timeout=2.0)
        except Exception:
            pass


def _shutdown_convert_executor() -> None:
    global _CONVERT_EXECUTOR
    with _CONVERT_EXECUTOR_LOCK:
        executor = _CONVERT_EXECUTOR
        _CONVERT_EXECUTOR = None
    if executor is not None:
        try:
            executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


def _before_fork_convert_executor() -> None:
    _CONVERT_EXECUTOR_LOCK.acquire()


def _after_fork_parent_convert_executor() -> None:
    _CONVERT_EXECUTOR_LOCK.release()


def _reset_convert_executor_after_fork() -> None:
    global _CONVERT_EXECUTOR, _CONVERT_EXECUTOR_LOCK
    _CONVERT_EXECUTOR = None
    _CONVERT_EXECUTOR_LOCK = threading.Lock()


atexit.register(_shutdown_convert_executor)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork_convert_executor,
        after_in_parent=_after_fork_parent_convert_executor,
        after_in_child=_reset_convert_executor_after_fork,
    )


def get_openai_convert_executor() -> ThreadPoolExecutor:
    """Return a process-wide bounded, pre-sized executor for request conversion."""
    global _CONVERT_EXECUTOR
    executor = _CONVERT_EXECUTOR
    if executor is not None:
        return executor
    with _CONVERT_EXECUTOR_LOCK:
        if _CONVERT_EXECUTOR is None:
            workers = _resolve_convert_workers()
            created = ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="openai_convert",
            )
            _prewarm_executor(created, workers)
            _CONVERT_EXECUTOR = created
        return _CONVERT_EXECUTOR


# Base class for specific endpoint handlers
class OpenAIServingBase(ABC):
    """Abstract base class for OpenAI endpoint handlers"""

    _enforce_model_validation: bool = False

    def __init__(self, tokenizer_manager: TokenizerManager):
        self.tokenizer_manager = tokenizer_manager
        self.allowed_custom_labels = (
            set(get_observability().tokenizer_metrics_allowed_custom_labels)
            if isinstance(self.tokenizer_manager.server_args, ServerArgs)
            and get_observability().tokenizer_metrics_allowed_custom_labels
            else None
        )
        # Pre-size the bounded conversion pool before serving requests so thread
        # count remains flat under sustained load.
        get_openai_convert_executor()

    def _parse_model_parameter(self, model: str) -> Tuple[str, Optional[str]]:
        """Parse 'base-model:adapter-name' syntax to extract LoRA adapter.

        Returns (base_model, adapter_name), preserving an exact served model
        name even when it contains colons (e.g. an object-storage URI).
        """
        if ":" not in model:
            return model, None

        served_model_name = self.tokenizer_manager.served_model_name
        if model == served_model_name:
            return model, None

        # Match the full served name before splitting URI schemes like s3://.
        if model.startswith(f"{served_model_name}:"):
            base_model = served_model_name
            adapter_name = model[len(served_model_name) + 1 :]
        else:
            base_model, adapter_name = model.split(":", 1)

        return base_model.strip(), adapter_name.strip() or None

    def _resolve_lora_path(
        self,
        request_model: str,
        explicit_lora_path: Optional[Union[str, List[Optional[str]]]],
    ) -> Optional[Union[str, List[Optional[str]]]]:
        """Resolve LoRA adapter with priority: model parameter > explicit lora_path.

        Returns adapter name or None. Supports both single values and lists (batches).
        """
        _, adapter_from_model = self._parse_model_parameter(request_model)

        # Model parameter adapter takes precedence
        if adapter_from_model is not None:
            return adapter_from_model

        # Fall back to explicit lora_path
        return explicit_lora_path

    def _validate_model_name(
        self, request: OpenAIServingRequest
    ) -> Optional[Tuple[str, int]]:
        """Validate that request.model is explicitly supplied and matches the served model."""
        fields_set = getattr(request, "model_fields_set", None)
        if fields_set is not None and "model" not in fields_set:
            return ("Field 'model' is required.", 400)
        model = getattr(request, "model", None)
        if not isinstance(model, str) or not model.strip():
            return ("Field 'model' must be a non-empty string.", 400)

        served_model_name = getattr(self.tokenizer_manager, "served_model_name", None)
        model_path = getattr(self.tokenizer_manager, "model_path", None)
        if not served_model_name and not model_path:
            return None

        base_model, adapter_name = self._parse_model_parameter(model)
        allowed = {name for name in (served_model_name, model_path) if name}
        if model in allowed or base_model in allowed:
            return None

        if getattr(self.tokenizer_manager, "enable_lora", False):
            lora_paths = getattr(self.tokenizer_manager, "lora_ref_cache", None) or {}
            if model in lora_paths or (adapter_name and adapter_name in lora_paths):
                return None

        expected_name = served_model_name or model_path
        return (
            f"Model '{model}' not found. Available model: '{expected_name}'.",
            404,
        )

    async def handle_request(
        self, request: OpenAIServingRequest, raw_request: Request
    ) -> Union[Any, StreamingResponse, ErrorResponse]:
        """Handle the specific request type with common pattern
        If you want to override this method, you should be careful to record the validation time.
        """
        received_time = monotonic_time()

        try:
            if self._enforce_model_validation:
                model_error = self._validate_model_name(request)
                if model_error is not None:
                    err_msg, status_code = model_error
                    err_type = (
                        "NotFoundError" if status_code == 404 else "BadRequestError"
                    )
                    return self.create_error_response(
                        err_msg, err_type=err_type, status_code=status_code
                    )

            # Validate request
            error_msg = self._validate_request(request)
            if error_msg:
                return self.create_error_response(error_msg)

            # Log the raw OpenAI request payload before conversion to tokenized form.
            request_logger = self.tokenizer_manager.request_logger
            if request_logger.log_requests and request_logger.log_requests_level >= 2:
                request_logger.log_openai_received_request(request, request=raw_request)

            # Convert off-loop using a bounded, pre-sized executor: jinja render
            # and full-prompt tokenization block the event loop on long prompts,
            # while the rust tokenizer releases the GIL.
            loop = asyncio.get_running_loop()
            adapted_request, processed_request = await loop.run_in_executor(
                get_openai_convert_executor(),
                self._convert_to_internal_request,
                request,
                raw_request,
            )

            if isinstance(adapted_request, (GenerateReqInput, EmbeddingReqInput)):
                # Only set timing fields if adapted_request supports them
                adapted_request.received_time = received_time

            # Note(Xinyuan): raw_request below is only used for detecting the connection of the client
            if hasattr(request, "stream") and request.stream:
                return await self._handle_streaming_request(
                    adapted_request, processed_request, raw_request
                )
            else:
                return await self._handle_non_streaming_request(
                    adapted_request, processed_request, raw_request
                )
        except HTTPException as e:
            return self.create_error_response(
                message=e.detail, err_type=str(e.status_code), status_code=e.status_code
            )
        except ValueError as e:
            return self.create_error_response(
                message=str(e),
                err_type="BadRequest",
                status_code=400,
            )
        except DS32EncodingError as e:
            logger.info(f"DS32EncodingError: {e}")
            return self.create_error_response(
                message=str(e),
                err_type="BadRequest",
                status_code=400,
            )
        except Exception as e:
            logger.exception(f"Error in request: {e}")
            return self.create_error_response(
                message=f"Internal server error: {str(e)}",
                err_type="InternalServerError",
                status_code=500,
            )

    @abstractmethod
    def _request_id_prefix(self) -> str:
        """Generate request ID based on request type"""
        pass

    def _generate_request_id_base(self, request: OpenAIServingRequest) -> Optional[str]:
        """Generate request ID based on request type"""
        return None

        # TODO(chang): the rid is used in io_strcut check and often violates `The rid should be a list` AssertionError
        # Temporarily return None in this function until the rid logic is clear.
        if rid := getattr(request, "rid", None):
            return rid

        return f"{self._request_id_prefix()}{uuid.uuid4().hex}"

    @abstractmethod
    def _convert_to_internal_request(
        self,
        request: OpenAIServingRequest,
        raw_request: Request = None,
    ) -> tuple[GenerateReqInput, OpenAIServingRequest]:
        """Convert OpenAI request to internal format"""
        pass

    async def _handle_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: OpenAIServingRequest,
        raw_request: Request,
    ) -> Union[StreamingResponse, ErrorResponse, ORJSONResponse]:
        """Handle streaming request

        Override this method in child classes that support streaming requests.
        """
        return self.create_error_response(
            message=f"{self.__class__.__name__} does not support streaming requests",
            err_type="NotImplementedError",
            status_code=501,
        )

    async def _handle_non_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: OpenAIServingRequest,
        raw_request: Request,
    ) -> Union[Any, ErrorResponse, ORJSONResponse]:
        """Handle non-streaming request

        Override this method in child classes that support non-streaming requests.
        """
        return self.create_error_response(
            message=f"{self.__class__.__name__} does not support non-streaming requests",
            err_type="NotImplementedError",
            status_code=501,
        )

    def _validate_request(self, _: OpenAIServingRequest) -> Optional[str]:
        """Validate request"""
        pass

    def create_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: int = 400,
        param: Optional[str] = None,
    ) -> ORJSONResponse:
        """Create an error response"""
        # TODO: remove fastapi dependency in openai and move response handling to the entrypoint
        error = ErrorResponse(
            object="error",
            message=message,
            type=err_type,
            param=param,
            code=status_code,
        )
        return ORJSONResponse(content=error.model_dump(), status_code=status_code)

    def create_streaming_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: int = 400,
    ) -> str:
        """Create a streaming error response"""
        error = ErrorResponse(
            object="error",
            message=message,
            type=err_type,
            param=None,
            code=status_code,
        )
        return json.dumps({"error": error.model_dump()})

    def extract_custom_labels(self, raw_request):
        if (
            not self.allowed_custom_labels
            or not get_observability().tokenizer_metrics_custom_labels_header
        ):
            return None

        custom_labels = None
        header = get_observability().tokenizer_metrics_custom_labels_header
        try:
            raw_labels = (
                orjson.loads(raw_request.headers.get(header))
                if raw_request and raw_request.headers.get(header)
                else None
            )
        except json.JSONDecodeError as e:
            logger.exception(f"Error in request: {e}")
            raw_labels = None

        if isinstance(raw_labels, dict):
            custom_labels = {
                label: value
                for label, value in raw_labels.items()
                if label in self.allowed_custom_labels
            }
        return custom_labels

    def extract_routing_key(self, raw_request):
        if raw_request is None:
            return None
        return raw_request.headers.get("x-smg-routing-key")

    def extract_routed_dp_rank_from_header(
        self, raw_request: Request, body_routed_dp_rank: Optional[int] = None
    ) -> Optional[int]:
        """Extract routed_dp_rank from HTTP header, with higher priority than routed_dp_rank in body.

        Header name: X-Data-Parallel-Rank (case-insensitive in HTTP/1.1/2)
        """
        if raw_request is None:
            return body_routed_dp_rank

        header_value = raw_request.headers.get("x-data-parallel-rank")
        if header_value is not None:
            try:
                header_dp_rank = int(header_value)
                if (
                    body_routed_dp_rank is not None
                    and header_dp_rank != body_routed_dp_rank
                ):
                    logger.debug(
                        f"X-Data-Parallel-Rank header ({header_dp_rank}) overrides "
                        f"body routed_dp_rank ({body_routed_dp_rank})"
                    )
                return header_dp_rank
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid X-Data-Parallel-Rank header: must be an integer, got '{header_value}'",
                )

        return body_routed_dp_rank
