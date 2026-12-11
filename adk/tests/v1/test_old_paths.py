import importlib
import pkgutil
import sys
from types import ModuleType

import pytest

import bat.v1

_V1_MODULES = [
    module.name
    for module in pkgutil.walk_packages(bat.v1.__path__, "bat.v1.")
    if "._" not in module.name
]


@pytest.mark.parametrize("name", _V1_MODULES)
def test_old_path_serves_the_v1_module_with_a_warning(monkeypatch, name):
    old = name.replace("bat.v1.", "bat.", 1)
    monkeypatch.delitem(sys.modules, old, raising=False)

    with pytest.warns(FutureWarning, match=f"{old} is deprecated"):
        moved = importlib.import_module(old)

    v1 = importlib.import_module(name)
    for key, value in vars(v1).items():
        if not key.startswith("_") and not isinstance(value, ModuleType):
            assert getattr(moved, key) is value, key
