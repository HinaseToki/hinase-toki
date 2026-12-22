"""YAML as the library's own files are read (.toki.yaml, .feel.yaml, song.yaml).

YAML 1.1 reads a bare `on` as true, and `on` is a note expression (a soft onset, ms): `{beat: 0, on: 40}` would be
the key True. Here a mapping key written `on`, exactly so and unquoted, is the word. Everything else is PyYAML's
safe loader: `on` as a value is still true, and so is a key written `yes`, `true` or `On`.
"""

from __future__ import annotations

from typing import Any

import yaml

BOOL, STR = "tag:yaml.org,2002:bool", "tag:yaml.org,2002:str"


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        if isinstance(node, yaml.MappingNode):  # (PyYAML itself says what else it was given)
            node.value = [(_word(key), value) for key, value in node.value]
        return super().construct_mapping(node, deep)


def _word(key: yaml.Node) -> yaml.Node:
    if isinstance(key, yaml.ScalarNode) and key.tag == BOOL and key.value == "on" and not key.style:
        return yaml.ScalarNode(STR, key.value, key.start_mark, key.end_mark)
    return key


def load(text: str) -> Any:
    """What yaml.safe_load gives, but a mapping key written `on` is "on". Raises yaml.YAMLError as it does."""
    return yaml.load(text, Loader=_Loader)  # noqa: S506 (a SafeLoader)
