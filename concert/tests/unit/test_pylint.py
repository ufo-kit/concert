"""Regression tests for Concert's Pylint integration."""

import os
import json
import subprocess
import sys
import textwrap

import pytest


pytest.importorskip("pylint")


def run_pylint(tmp_path, source, *messages):
    """Run Pylint on *source* and return its symbolic diagnostics."""
    module = tmp_path / "pylint_subject.py"
    module.write_text(textwrap.dedent(source), encoding="utf-8")
    environment = os.environ.copy()
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [project_root, environment.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pylint",
            "--rcfile=/dev/null",
            "--load-plugins=concert.pylint.parameterizable",
            "--defining-attr-methods=__init__,__new__,setUp,asyncSetUp,__post_init__,__ainit__",
            "--disable=all",
            f"--enable={','.join(messages)}",
            "--score=no",
            "--output-format=json2",
            str(module),
        ],
        check=False,
        capture_output=True,
        env=environment,
        text=True,
    )
    output = json.loads(result.stdout)
    assert output["statistics"]["messageTypeCount"]["fatal"] == 0, result.stdout + result.stderr
    return [message["symbol"] for message in output["messages"]]


def test_parameter_methods_and_unknown_members(tmp_path):
    """Known inherited methods exist while unknown members remain errors."""
    messages = run_pylint(
        tmp_path,
        """
        from concert.base import Parameter, Parameterizable

        class Parent(Parameterizable):
            value = Parameter()

        class Child(Parent):
            pass

        device = Child.__new__(Child)

        async def use(dependency):
            await device.get_value(wait_on=dependency)
            await device.set_value(1, wait_on=dependency)
            await device.get_target_value(wait_on=dependency)
            await device.get_typo()
            device.missing
        """,
        "no-member",
        "unexpected-keyword-arg",
        "too-many-function-args",
        "no-value-for-parameter",
        "abstract-method",
    )
    assert messages == ["no-member", "no-member"]


def test_parameter_methods_are_concrete(tmp_path):
    """Runtime-installed wrappers must not make subclasses appear abstract."""
    messages = run_pylint(
        tmp_path,
        """
        import abc
        from concert.base import Parameter, Parameterizable

        class Parent(Parameterizable, abc.ABC):
            value = Parameter()

        class Child(Parent):
            pass
        """,
        "abstract-method",
    )
    assert messages == []


def test_parameter_method_signatures(tmp_path):
    """Synthetic methods expose their exact runtime call signatures."""
    messages = run_pylint(
        tmp_path,
        """
        from concert.base import Parameter, Parameterizable

        class Device(Parameterizable):
            value = Parameter()

        device = Device.__new__(Device)

        async def use():
            await device.get_value(unknown=True)
            await device.set_value()
            await device.set_value(1, 2, 3)
        """,
        "unexpected-keyword-arg",
        "too-many-function-args",
        "no-value-for-parameter",
    )
    assert messages == [
        "unexpected-keyword-arg",
        "no-value-for-parameter",
        "too-many-function-args",
    ]


def test_parameter_subclasses_and_quantity_decorator(tmp_path):
    """Custom Parameter types and the quantity decorator are supported."""
    messages = run_pylint(
        tmp_path,
        """
        from concert.quantities import q
        from concert.base import Parameter, Parameterizable, quantity

        class CustomParameter(Parameter):
            pass

        class Device(Parameterizable):
            custom = CustomParameter()

            @quantity(q.mm)
            async def position(self):
                return 0 * q.mm

        device = Device.__new__(Device)

        async def use():
            await device.get_custom()
            await device.get_position()
        """,
        "no-member",
    )
    assert messages == []


def test_ainit_is_an_attribute_defining_method(tmp_path):
    """Attributes initialized in __ainit__ are not reported as late."""
    messages = run_pylint(
        tmp_path,
        """
        from concert.base import AsyncObject

        class Device(AsyncObject):
            async def __ainit__(self):
                self.initialized = True

            def change(self):
                self.too_late = True
        """,
        "attribute-defined-outside-init",
    )
    assert messages == ["attribute-defined-outside-init"]


def test_ainit_accepts_only_keyword_arguments(tmp_path):
    """Only self may be positional in cooperative async constructors."""
    messages = run_pylint(
        tmp_path,
        """
        class Valid:
            async def __ainit__(self, *, required, optional=None, **kwargs):
                pass

        class AlsoValid:
            async def __ainit__(self, **kwargs):
                pass

        class Positional:
            async def __ainit__(self, required, optional=None, **kwargs):
                pass

        class VarArgs:
            async def __ainit__(self, *args, **kwargs):
                pass
        """,
        "ainit-positional-arguments",
    )
    assert messages == [
        "ainit-positional-arguments",
        "ainit-positional-arguments",
    ]


def test_cooperative_ainit_rules(tmp_path):
    """Async constructors must be async and call super with keywords."""
    messages = run_pylint(
        tmp_path,
        """
        from concert.base import AsyncObject

        class Valid(AsyncObject):
            async def __ainit__(self, *, value, **kwargs):
                await super().__ainit__(value=value, **kwargs)

        class Synchronous(AsyncObject):
            def __ainit__(self, **kwargs):
                super().__ainit__(**kwargs)

        class PositionalSuper(AsyncObject):
            async def __ainit__(self, *, value, **kwargs):
                await super().__ainit__(value, **kwargs)

        class MissingSuper(AsyncObject):
            async def __ainit__(self, **kwargs):
                pass
        """,
        "ainit-must-be-async",
        "ainit-super-positional-arguments",
        "ainit-missing-super-call",
    )
    assert messages == [
        "ainit-must-be-async",
        "ainit-super-positional-arguments",
        "ainit-missing-super-call",
    ]


def test_parameter_accessor_rules(tmp_path):
    """Internal accessors must match existing parameters and their signatures."""
    messages = run_pylint(
        tmp_path,
        """
        from concert.base import Parameter, Parameterizable

        class Device(Parameterizable):
            value = Parameter()

            async def _get_value(self):
                return 1

            async def _set_value(self, value):
                pass

            def _get_target_value(self):
                return 1

            async def _get_vlaue(self):
                return 1

        class WrongSignature(Parameterizable):
            value = Parameter()

            async def _get_value(self, extra):
                return extra

            async def _set_value(self):
                pass
        """,
        "parameter-accessor-must-be-async",
        "parameter-accessor-signature",
        "parameter-accessor-without-parameter",
    )
    assert messages == [
        "parameter-accessor-must-be-async",
        "parameter-accessor-without-parameter",
        "parameter-accessor-signature",
        "parameter-accessor-signature",
    ]
