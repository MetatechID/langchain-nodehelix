"""NodeHelix chat models."""

from __future__ import annotations

from typing import Any, Literal, Self

import openai
from langchain_core.language_models import LangSmithParams, LanguageModelInput
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.utils import from_env, secret_from_env
from langchain_openai.chat_models.base import BaseChatOpenAI
from pydantic import ConfigDict, Field, SecretStr, model_validator

DEFAULT_API_BASE = "https://nodehelix.io/api/v1"


class ChatNodeHelix(BaseChatOpenAI):
    """DeepSeek, GLM and Seed chat models through the NodeHelix API.

    Set `NODEHELIX_API_KEY`, or pass `api_key`.

    ```python
    from langchain_nodehelix import ChatNodeHelix

    llm = ChatNodeHelix(model="deepseek-v4.1-flash")
    llm.invoke("Write a haiku about Jakarta.")
    ```
    """

    model_name: str = Field(alias="model")
    """Model ID. The live list is at https://nodehelix.io/api/v1/models."""
    api_key: SecretStr | None = Field(
        default_factory=secret_from_env("NODEHELIX_API_KEY", default=None)
    )
    """API key. Read from `NODEHELIX_API_KEY` if not given."""
    api_base: str = Field(
        alias="base_url",
        default_factory=from_env("NODEHELIX_BASE_URL", default=DEFAULT_API_BASE),
    )
    """Base URL. Read from `NODEHELIX_BASE_URL` if not given."""
    stream_usage: bool | None = True
    """Whether a streamed answer ends with its token counts."""

    model_config = ConfigDict(populate_by_name=True)

    @property
    def _llm_type(self) -> str:
        return "chat-nodehelix"

    @property
    def lc_secrets(self) -> dict[str, str]:
        return {"api_key": "NODEHELIX_API_KEY"}

    def _get_ls_params(
        self, stop: list[str] | None = None, **kwargs: Any
    ) -> LangSmithParams:
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = "nodehelix"
        return params

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """Build the clients from NodeHelix settings only, never from `OPENAI_*`."""
        if not (self.api_key and self.api_key.get_secret_value()):
            msg = "Set NODEHELIX_API_KEY or pass api_key."
            raise ValueError(msg)
        params: dict[str, Any] = {
            "api_key": self.api_key.get_secret_value(),
            "base_url": self.api_base,
            "timeout": self.request_timeout,
            "default_headers": self.default_headers,
            "default_query": self.default_query,
        }
        if self.max_retries is not None:
            params["max_retries"] = self.max_retries
        if not self.client:
            self.root_client = openai.OpenAI(**params, http_client=self.http_client)
            self.client = self.root_client.chat.completions
        if not self.async_client:
            self.root_async_client = openai.AsyncOpenAI(
                **params, http_client=self.http_async_client
            )
            self.async_client = self.root_async_client.chat.completions
        return self

    def _use_responses_api(self, payload: dict) -> bool:
        return False  # NodeHelix has Chat Completions only.

    def _create_chat_result(
        self,
        response: dict | openai.BaseModel,
        generation_info: dict | None = None,
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump()
        for generation, choice in zip(
            result.generations, data.get("choices") or [], strict=False
        ):
            message = generation.message
            message.response_metadata["model_provider"] = "nodehelix"
            reasoning = choice["message"].get("reasoning_content")
            if reasoning:
                message.additional_kwargs["reasoning_content"] = reasoning
        return result

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> ChatGenerationChunk | None:
        result = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        choices = chunk.get("choices")
        if result and choices and isinstance(result.message, AIMessageChunk):
            result.message.response_metadata["model_provider"] = "nodehelix"
            reasoning = (choices[0].get("delta") or {}).get("reasoning_content")
            if reasoning:
                result.message.additional_kwargs["reasoning_content"] = reasoning
        return result

    def with_structured_output(
        self,
        schema: Any = None,
        *,
        method: Literal[
            "function_calling", "json_mode", "json_schema"
        ] = "function_calling",
        include_raw: bool = False,
        strict: bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        """Return answers that match `schema`.

        NodeHelix documents tools and JSON mode, but not JSON schemas, so
        `json_schema` uses a tool call instead.
        """
        if method == "json_schema":
            method = "function_calling"
        return super().with_structured_output(
            schema, method=method, include_raw=include_raw, strict=strict, **kwargs
        )
