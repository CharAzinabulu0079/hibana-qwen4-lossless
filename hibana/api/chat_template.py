"""Render the snapshot's chat template exactly as the reference server does."""

from __future__ import annotations

from pathlib import Path

import jinja2
import jinja2.ext
import jinja2.nodes


def _raise_exception(message: str):
    raise jinja2.exceptions.TemplateError(message)


class _AssistantMask(jinja2.ext.Extension):
    """`{% generation %}`/`{% endgeneration %}`: transformers' markers for `return_assistant_tokens_mask`, which
    render nothing. Qwen4-35B-A3B's template wraps each assistant turn in them, so plain Jinja refuses the template
    ("Encountered unknown tag 'generation'"); as a block that expands to its own body the render is unchanged."""

    tags = {"generation"}

    def parse(self, parser):
        node = jinja2.nodes.Scope(lineno=next(parser.stream).lineno)
        node.body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return node


class ChatTemplate:
    def __init__(self, snap: Path, defaults: tuple[tuple[str, object], ...] = ()):
        self.defaults = dict(defaults)  # the target's template variables; a render's own kwargs win
        env = jinja2.Environment(
            loader=jinja2.BaseLoader(),
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True,
            extensions=["jinja2.ext.loopcontrols", _AssistantMask],
            undefined=jinja2.Undefined,
        )
        env.globals["raise_exception"] = _raise_exception
        env.filters["tojson"] = jinja2.filters.do_tojson if hasattr(jinja2.filters, "do_tojson") else None
        src = (snap / "chat_template.jinja").read_text()
        self._template = env.from_string(src)
        self._no_medium_effort = "('xhigh', 'high', 'low', 'off')" in src

    def render(
        self,
        messages: list[dict],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        tools: list | None = None,
        **kwargs,
    ) -> str:
        return self._template.render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            tools=tools,
            **self._normalize_kwargs({**self.defaults, **kwargs}),
        )

    def _normalize_kwargs(self, kw: dict) -> dict:
        if getattr(self, "_no_medium_effort", False) and kw.get("reasoning_effort") == "medium":
            kw = dict(kw)
            kw["reasoning_effort"] = "high"
        return kw
