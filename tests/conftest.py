"""Shared pytest fixtures for PyHarness tests."""

from __future__ import annotations

import importlib

import pytest

from pyharness.plugins.llm import entry as llm
from pyharness.schema import AgentConfig, HarnessConfig, LLMResponse

# Entry points declared in pyproject.toml under
# [project.entry-points."pyharness.plugins"]. Kept in sync manually.
_ENTRY_POINT_PLUGINS: tuple[tuple[str, str], ...] = (
    ("builtin", "pyharness.plugins.builtin"),
    ("llm", "pyharness.plugins.llm.entry"),
    ("context-compaction", "pyharness.plugins.context_compaction"),
    ("guard-approval", "pyharness.plugins.guard_approval"),
    ("ui-cli", "pyharness.plugins.ui_cli"),
    ("fs", "pyharness.plugins.tool_fs"),
    ("web", "pyharness.plugins.tool_web"),
    ("memory", "pyharness.plugins.session_store"),
    ("subagent", "pyharness.plugins.tool_subagent"),
    ("workflow", "pyharness.plugins.workflow"),
    ("mcp", "pyharness.plugins.mcp_client"),
    ("python-exec", "pyharness.plugins.tool_python_exec"),
)


@pytest.fixture()
def entry_point_plugins():
    """Register the declared entry-point plugins on harnesses built by tests.

    A source checkout (``PYTHONPATH=src`` without ``pip install -e .``) has no
    installed distribution metadata, so ``Harness(auto_load_entry_points=True)``
    loads nothing. Tests that rely on entry-point plugins (``llm``, ``builtin``,
    ...) would then fail for reasons unrelated to the code under test. When the
    package *is* installed this is a no-op: the harness registry is already
    populated by pluggy.
    """

    def _ensure(harness) -> None:
        if not harness.config.auto_load_entry_points:
            return
        if harness._plugin_registry:
            return
        for name, module_path in _ENTRY_POINT_PLUGINS:
            try:
                module = importlib.import_module(module_path)
            except ImportError:
                continue
            try:
                harness.register_plugin(module, name=name)
            except Exception:
                continue

    return _ensure


@pytest.fixture()
def mock_llm():
    """Fixture that provides a network-free dummy LLM provider.

    Usage::

        async def test_something(mock_llm):
            h = Harness(config=HarnessConfig(auto_load_entry_points=False))
            h.register_plugin(mock_llm)
            h.initialize()
    """
    llm.clear()
    provider = llm.use_dummy(
        models=("mock-model",),
        plan=[LLMResponse(model="mock-model", content="Mock LLM response")],
    )
    return provider
