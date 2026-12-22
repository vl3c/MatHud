"""The registry of local LLM providers."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Type

if TYPE_CHECKING:
    from server.providers.local.local_llm_base import LocalLLMBase

_logger = logging.getLogger("mathud")


class LocalProviderRegistry:
    """Registry for local LLM providers.

    Manages registration and discovery of local LLM backends like llama-server.
    """

    _providers: Dict[str, Type["LocalLLMBase"]] = {}

    @classmethod
    def register(cls, provider_name: str, provider_class: Type["LocalLLMBase"]) -> None:
        """Register a local LLM provider.

        Args:
            provider_name: Unique provider identifier (e.g., 'local_agent')
            provider_class: The provider class
        """
        cls._providers[provider_name] = provider_class
        _logger.info(f"Registered local provider: {provider_name}")

    @classmethod
    def get_provider_class(cls, provider_name: str) -> Optional[Type["LocalLLMBase"]]:
        """Get the provider class by name.

        Args:
            provider_name: The provider identifier

        Returns:
            The provider class, or None if not registered
        """
        return cls._providers.get(provider_name)

    @classmethod
    def is_provider_available(cls, provider_name: str) -> bool:
        """Check if a local provider is available (server running).

        Args:
            provider_name: The provider identifier

        Returns:
            True if the provider's server is accessible
        """
        provider_class = cls._providers.get(provider_name)
        if provider_class is None:
            return False

        try:
            # Create a temporary instance to check availability
            # We use a minimal init pattern here
            instance = object.__new__(provider_class)
            return instance._is_available()
        except Exception as e:
            _logger.debug(f"Provider {provider_name} availability check failed: {e}")
            return False

    @classmethod
    def get_available_providers(cls) -> List[str]:
        """Get list of available local providers.

        Returns:
            List of provider names with accessible servers
        """
        available = []
        for name in cls._providers:
            if cls.is_provider_available(name):
                available.append(name)
        return available

    @classmethod
    def get_registered_providers(cls) -> List[str]:
        """Get list of registered provider names.

        Returns:
            List of registered provider names
        """
        return list(cls._providers.keys())
