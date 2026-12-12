"""Every ship_of_theseus import in the experiment and presentation scripts names something the package defines."""
import ast
import importlib

import pytest

from conftest import ROOT

SCRIPTS = sorted(p for d in ("experiments", "presentation/scripts", "presentation/manim") for p in (ROOT / d).rglob("*.py"))


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_package_imports_resolve(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("ship_of_theseus"):
            module = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(module, alias.name), f"{node.module}.{alias.name}"
