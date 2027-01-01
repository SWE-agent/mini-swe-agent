import os

from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.litellm_response_model import LitellmResponseModel


class _XinduMixin:
    def __init__(self, **kwargs):
        self._api_key = os.getenv("XINDU_API_KEY", "").strip()
        if not self._api_key:
            raise ValueError("Set XINDU_API_KEY before using Xindu. Get an API key at https://xindu.xyz")
        if {"api_key", "api_base", "base_url", "client", "custom_llm_provider"}.intersection(
            kwargs.get("model_kwargs", {})
        ):
            raise ValueError(
                "Xindu uses its own endpoint and XINDU_API_KEY. Remove connection overrides from model_kwargs."
            )
        super().__init__(**kwargs)

    def _query(self, messages: list[dict], **kwargs):
        return super()._query(
            messages, api_base="https://xindu.xyz/v1", api_key=self._api_key, custom_llm_provider="openai", **kwargs
        )


class XinduResponseModel(_XinduMixin, LitellmResponseModel):
    """Use Xindu with the Responses API."""


class XinduChatModel(_XinduMixin, LitellmModel):
    """Use Xindu with Chat Completions."""
