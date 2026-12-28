"""Everything public is explained: a type and a description for every argument, an example that runs,
and a page of its own."""

import dataclasses
import doctest
import inspect
import re
from pathlib import Path

import pytest

import omnipower as op
from omnipower.comparison import comparison_design
from omnipower.questions import correlation_design

ROOT = Path(__file__).parents[1]
MADE_BY_US = ("Study", "Result", "CutoffResult", "PowerCurve", "Reference")      # nobody calls these themselves


def page(name):
    return (ROOT / f"guide/api/{name}.md").read_text(encoding="utf-8")


def members(name):
    """The methods and properties that the page of a class shows."""
    found = re.search(r"members: \[(.*)\]", page(name))
    return found[1].split(", ") if found and found[1] else []


def explained(thing, section):
    """Names in one section of a docstring."""
    text = re.search(rf"^{section}:\n((?:    .*\n?|\n)+)", inspect.getdoc(thing) or "", re.M)
    return re.findall(r"^    \**(\w+): \S", text[1], re.M) if text else []


def functions():
    """What users call, with where its arguments are explained."""
    for name in op.__all__:
        thing = getattr(op, name)
        if not inspect.isclass(thing):
            yield name, thing, thing
            continue
        if name not in MADE_BY_US:
            yield name, thing.__init__, thing
        for member in members(name):
            method = getattr(thing, member)
            if callable(method):
                yield f"{name}.{member}", method, method


@pytest.mark.parametrize("name", op.__all__)
def test_has_a_page(name):
    assert f"::: omnipower.{name}\n" in page(name)
    assert f"api/{name}.md" in (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert f"(api/{name}.md)" in (ROOT / "guide/reference.md").read_text(encoding="utf-8")


def test_every_argument_is_explained():
    checked = 0
    for name, function, explains in functions():
        given = inspect.signature(function)
        names = [k for k in given.parameters if k not in ("self", "cls")]
        assert explained(explains, "Args") == names, name
        for k in names:
            assert given.parameters[k].annotation is not inspect.Parameter.empty, f"{name}: {k}"
            assert (given.parameters[k].kind is not inspect.Parameter.VAR_KEYWORD
                    or name == "PowerCurve.plot"), f"{name}: {k}"      # its style is matplotlib's to explain
        assert given.return_annotation is not inspect.Signature.empty, name
        assert inspect.getdoc(explains).isascii(), name      # or help() fails on some consoles
        assert function.__name__ == "__init__" or "\nReturns:\n" in inspect.getdoc(explains), name
        checked += len(names)
    assert checked > 100


@pytest.mark.parametrize("name", MADE_BY_US[1:])
def test_every_field_is_explained(name):
    thing = getattr(op, name)
    assert explained(thing, "Attributes") == [f.name for f in dataclasses.fields(thing)]


@pytest.mark.parametrize("name", MADE_BY_US)
def test_pages_leave_out_no_method(name):
    own = [k for k, v in vars(getattr(op, name)).items() if not k.startswith("_") and (callable(v) or isinstance(v, property))]
    assert sorted(members(name)) == sorted(own)


@pytest.mark.parametrize("plan, design", [(op.plan_comparison, comparison_design),
                                          (op.plan_correlation, correlation_design)])
def test_plans_show_the_options_that_are_checked(plan, design):
    shown, real = ({k: (v.default, v.kind) for k, v in inspect.signature(f).parameters.items()} for f in (plan, design))
    assert shown == real


@pytest.mark.parametrize("name", op.__all__)
def test_examples_print_what_they_show(name):
    thing = getattr(op, name)
    places = [thing] + [getattr(thing, k) for k in (members(name) if inspect.isclass(thing) else [])]
    examples = [e for place in places if inspect.getdoc(place)
                for e in doctest.DocTestParser().get_examples(inspect.getdoc(place))]
    assert examples
    run = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    for place in places:
        text = inspect.getdoc(place) or ""
        run.run(doctest.DocTestParser().get_doctest(text, {"op": op}, name, None, 0))
    assert not run.failures
