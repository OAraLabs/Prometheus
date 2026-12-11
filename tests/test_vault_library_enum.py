"""The vault tools name the libraries a run may use in their ``library`` argument's enum.

A local run sends ``vault_search`` and ``vault_read`` as skeletons (context/tool_stubs.py), whose one line of
description clips the library catalog, so the names reach a local model through the enum. The enum is the
catalog's own list (one helper, read once per schema), is left out where there is no list to give, leaves out
a sensitive library on a held run, and a stub carries all of it or none.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from prometheus.config.paths import ReferenceLibrary, set_libraries, set_vault_root
from prometheus.context.tool_stubs import MAX_STUB_ENUM, catalog, sanitize, skeleton
from prometheus.tools.base import ToolRegistry
from prometheus.tools.builtin.vault import VaultReadTool, VaultSearchTool, set_brain_extension

_VAULT_TOOLS = ("vault_search", "vault_read")


@pytest.fixture(autouse=True)
def _reset_library_globals():
    yield
    set_libraries(None)
    set_vault_root(None)
    set_brain_extension(None)


def _attach(tmp_path: Path, *libs: tuple[str, str, bool]) -> None:
    out = []
    for name, desc, sensitive in libs:
        (tmp_path / name).mkdir()
        out.append(ReferenceLibrary(name=name, path=tmp_path / name, description=desc, sensitive=sensitive))
    set_libraries(out)


def _two_libraries(tmp_path: Path) -> None:
    _attach(tmp_path, ("zeta", "Private strategy notes", True), ("alpha", "Public appliance guides", False))


def _registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(VaultSearchTool())
    reg.register(VaultReadTool())
    return reg


def _library_prop(schema: dict) -> dict:
    return (schema.get("input_schema") or schema.get("parameters") or {})["properties"]["library"]


def _enum(schema: dict) -> list[str] | None:
    """The library enum of a vault tool's schema: pydantic's shape (anyOf string/null) or a sanitized one."""
    prop = _library_prop(schema)
    if "enum" in prop:
        return prop["enum"]
    found = [o["enum"] for o in prop.get("anyOf") or [] if "enum" in o]
    return found[0] if found else None


def _catalog_names(description: str) -> list[str]:
    """The names vault_search's description lists after "Attached libraries:" (none without a catalog)."""
    marker = " Attached libraries: "
    if marker not in description:
        return []
    return [entry.split(" (", 1)[0] for entry in description.split(marker, 1)[1].rstrip(".").split("; ")]


def _advertise(registry: ToolRegistry, resolver=None, loader=None) -> dict[str, dict]:
    from prometheus.engine.agent_loop import resolve_run_advertisement

    ctx = SimpleNamespace(tool_loader=loader, tool_registry=registry, profile_resolver=resolver, adapter=None)
    adv = resolve_run_advertisement(ctx, tools_enabled=True, effective_session_id="s1")
    return {s["name"]: s for s in adv.schemas}


def _held():
    from prometheus.permissions.origins import capability_profile

    held = capability_profile("voice_box")
    assert held is not None and getattr(held, "held", False)
    return held


def test_the_enum_is_the_description_catalog_in_both_formats(tmp_path: Path) -> None:
    _two_libraries(tmp_path)
    search, read = VaultSearchTool(), VaultReadTool()
    api = search.to_api_schema()
    names = _catalog_names(api["description"])
    assert names == ["alpha", "zeta"]
    for schema in (api, search.to_openai_schema()["function"], read.to_api_schema(),
                   read.to_openai_schema()["function"]):
        assert _enum(schema) == names
    # Still optional, and the schema is valid JSON Schema that takes a listed name or none, nothing else.
    jsonschema = pytest.importorskip("jsonschema")
    input_schema = api["input_schema"]
    jsonschema.Draft202012Validator.check_schema(input_schema)
    assert "library" not in input_schema.get("required", [])
    validate = jsonschema.Draft202012Validator(input_schema).is_valid
    assert validate({"query": "x"}) and validate({"query": "x", "library": None})
    assert validate({"query": "x", "library": "alpha"})
    assert not validate({"query": "x", "library": "nope"})
    # The pydantic model itself is unchanged: an unknown name still reaches the tool, which names the choices.
    assert "enum" not in json.dumps(VaultSearchTool.input_model.model_json_schema())


def test_a_held_run_gets_neither_name_nor_enum_entry_for_a_sensitive_library(tmp_path: Path) -> None:
    from prometheus.config.profiles import RUN_PROFILE

    _two_libraries(tmp_path)
    reg = _registry()
    held = _held()
    schemas = _advertise(reg, resolver=lambda sid=None: held)
    assert _catalog_names(schemas["vault_search"]["description"]) == ["alpha"]
    for name in _VAULT_TOOLS:
        assert _enum(schemas[name]) == ["alpha"], name
        assert "zeta" not in json.dumps(schemas[name])
    assert RUN_PROFILE.get() is None                     # the hold is not left behind
    # Admission: an unheld run is offered both.
    open_schemas = _advertise(reg)
    for name in _VAULT_TOOLS:
        assert _enum(open_schemas[name]) == ["alpha", "zeta"]


@pytest.mark.parametrize("case", ["none attached", "implicit default", "held, all sensitive"])
def test_no_visible_library_means_no_enum(tmp_path: Path, case: str) -> None:
    resolver = None
    if case == "none attached":
        set_libraries([])
    elif case == "implicit default":
        (tmp_path / "vault").mkdir()
        set_libraries([ReferenceLibrary(name="default", path=tmp_path / "vault", description="", sensitive=False)])
    else:
        _attach(tmp_path, ("zeta", "Private strategy notes", True))
        held = _held()
        resolver = lambda sid=None: held  # noqa: E731
    schemas = _advertise(_registry(), resolver=resolver)
    for name in _VAULT_TOOLS:
        assert _enum(schemas[name]) is None, name
        assert "enum" not in json.dumps(schemas[name]), name
        assert "enum" not in skeleton(schemas[name])["input_schema"]["properties"]["library"]
    assert _catalog_names(schemas["vault_search"]["description"]) == []


def test_a_stub_carries_every_library_name_however_many(tmp_path: Path) -> None:
    names = [f"lib{i:02d}" for i in range(MAX_STUB_ENUM + 4)]
    _attach(tmp_path, *((n, f"Library {n}", False) for n in names))
    schemas = list(_advertise(_registry()).values())
    block, undescribed = catalog(schemas)
    assert set(_VAULT_TOOLS) <= undescribed               # both are sent as skeletons on a local run
    for stub in block:
        assert stub["input_schema"]["properties"]["library"]["enum"] == names, stub["name"]
    # ... and only these two: any other enum longer than the cap is still left whole to the refusal.
    other = {"name": "other", "description": "x", "input_schema": {"type": "object", "properties": {
        "library": {"type": "string", "enum": names}}}}
    assert "enum" not in skeleton(other)["input_schema"]["properties"]["library"]
    # The full (sanitized) schema a cloud or full-schema run sends lists them all too.
    assert sanitize(schemas[0]["input_schema"])["properties"]["library"]["enum"] == names


def test_the_enum_is_built_with_the_description_once_per_run(tmp_path: Path, monkeypatch) -> None:
    """The run's tools are built once, at run start (resolve_run_advertisement), description and enum in one
    call from one read of the libraries; a library attached afterwards reaches both, and only from the next run."""
    import prometheus.tools.builtin.vault as vault

    _two_libraries(tmp_path)
    reg = _registry()
    held = _held()
    loader = SimpleNamespace(
        resolve_deferred=lambda adapter: (True, "test: local"),
        schemas_for_run=lambda deferred: reg.to_api_schema(),
        catalog_mode="stubs",
    )
    frozen: dict[str, str] = {}
    for label, resolver, expect in (("open", None, ["alpha", "zeta"]),
                                    ("held", lambda sid=None: held, ["alpha"])):
        run = _advertise(reg, resolver=resolver, loader=loader)
        frozen[label] = json.dumps(run, sort_keys=True)
        # Under stubs the skeleton's description is clipped; the full schema shows the catalog it was built with.
        full = _advertise(reg, resolver=resolver)
        assert _catalog_names(full["vault_search"]["description"]) == expect
        for name in _VAULT_TOOLS:
            assert _enum(full[name]) == expect
            assert run[name]["input_schema"]["properties"]["library"]["enum"] == expect
        # Byte-stable across rounds: asking again with nothing changed gives the same catalog.
        assert json.dumps(_advertise(reg, resolver=resolver, loader=loader), sort_keys=True) == frozen[label]

    # A library attached later: the next run's description and enum both name it, together.
    (tmp_path / "beta").mkdir()
    set_libraries([*vault.get_libraries(),
                   ReferenceLibrary(name="beta", path=tmp_path / "beta", description="More", sensitive=False)])
    later = _advertise(reg)
    assert _catalog_names(later["vault_search"]["description"]) == ["alpha", "beta", "zeta"]
    assert all(_enum(later[name]) == ["alpha", "beta", "zeta"] for name in _VAULT_TOOLS)
    assert "beta" not in frozen["open"]

    # One read per schema: a helper that answered differently on a second call could not split the two.
    calls: list[int] = []
    real = vault._visible_libraries

    def counting():
        calls.append(1)
        return real()

    monkeypatch.setattr(vault, "_visible_libraries", counting)
    VaultSearchTool().to_api_schema()
    assert len(calls) == 1


@pytest.fixture
def search():
    # Function scope, so the suite's per-test config and data dirs apply: a module-scoped registry was built before
    # them and picked up the skills installed on the machine running the tests (an `obsidian` skill outranked it).
    from prometheus.__main__ import create_tool_registry

    reg = create_tool_registry({})
    tool = next(t for t in reg.list_tools() if t.name == "tool_search")
    tool.set_registry(reg)
    return tool


@pytest.mark.parametrize("query", ["obsidian", "notes", "knowledge base", "past decisions"])
def test_plain_words_for_the_vault_find_vault_search_first(search, query: str) -> None:
    ranked = [e["name"] for e in json.loads(search._handle_search(query).output)]
    assert ranked[0] == "vault_search", ranked
