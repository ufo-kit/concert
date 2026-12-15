"""Pylint support for Concert's dynamically installed parameter methods.

``Parameterizable`` installs ``get_*``, ``set_*`` and ``get_target_*`` methods
at runtime for every class-level :class:`concert.base.Parameter`.  The Astroid
transform below mirrors that small, deterministic part of the runtime API.  It
does not suppress Pylint messages, so misspelled and otherwise unknown members
continue to be reported.
"""

from difflib import get_close_matches
from typing import TYPE_CHECKING

import astroid
from astroid import nodes
from astroid.util import safe_infer
from pylint.checkers import BaseChecker

if TYPE_CHECKING:
    from pylint.lint import PyLinter


PARAMETERIZABLE_QNAME = "concert.base.Parameterizable"
PARAMETER_QNAME = "concert.base.Parameter"
QUANTITY_DECORATOR_QNAME = "concert.base.quantity"
ASYNC_OBJECT_QNAME = "concert.base.AsyncObject"
LIMIT_ACCESSOR_SUFFIXES = (
    "_lower_user_limit",
    "_upper_user_limit",
    "_lower_external_limit",
    "_upper_external_limit",
)


class AsyncInitSignatureChecker(BaseChecker):
    """Check cooperative async constructors and parameter accessors."""

    name = "concert-async-init-signature"
    msgs = {
        "E9001": (
            "__ainit__ parameters must be keyword-only; positional parameters: %s",
            "ainit-positional-arguments",
            "Used when __ainit__ accepts positional parameters other than self "
            "or accepts arbitrary positional arguments.",
        ),
        "E9002": (
            "__ainit__ must be declared with 'async def'",
            "ainit-must-be-async",
            "Used when a class declares a synchronous __ainit__ method.",
        ),
        "E9003": (
            "super().__ainit__ must be called with keyword arguments only",
            "ainit-super-positional-arguments",
            "Used when positional arguments are passed to super().__ainit__.",
        ),
        "E9004": (
            "__ainit__ does not call super().__ainit__",
            "ainit-missing-super-call",
            "Used when an AsyncObject subclass breaks cooperative initialization.",
        ),
        "E9005": (
            "Parameter accessor %s must be declared with 'async def'",
            "parameter-accessor-must-be-async",
            "Used when an internal Concert parameter accessor is synchronous.",
        ),
        "E9006": (
            "Invalid signature for parameter accessor %s; expected %s",
            "parameter-accessor-signature",
            "Used when an internal Concert parameter accessor has an invalid signature.",
        ),
        "W9001": (
            "Parameter accessor %s has no corresponding Parameter %s",
            "parameter-accessor-without-parameter",
            "Used when an accessor-like method has no corresponding class parameter.",
        ),
    }

    def visit_functiondef(self, node):
        """Check synchronous functions named __ainit__ as well."""
        self._check_ainit(node)
        self._check_accessor(node)

    def visit_asyncfunctiondef(self, node):
        """Check asynchronous __ainit__ signatures."""
        self._check_ainit(node)
        self._check_accessor(node)

    def visit_call(self, node):
        """Reject positional arguments passed through cooperative initialization."""
        if self._is_super_ainit_call(node) and node.args:
            self.add_message("ainit-super-positional-arguments", node=node)

    def _check_ainit(self, node):
        if node.name != "__ainit__" or not isinstance(node.parent, nodes.ClassDef):
            return

        if not isinstance(node, nodes.AsyncFunctionDef):
            self.add_message("ainit-must-be-async", node=node)

        positional = [*node.args.posonlyargs, *node.args.args]
        invalid = [argument.name for argument in positional[1:]]
        if node.args.vararg:
            invalid.append(f"*{node.args.vararg}")
        if invalid:
            self.add_message(
                "ainit-positional-arguments",
                node=node,
                args=", ".join(invalid),
            )

        if self._requires_super_call(node.parent) and not any(
            self._is_super_ainit_call(call) for call in node.nodes_of_class(nodes.Call)
        ):
            self.add_message("ainit-missing-super-call", node=node)

    def _check_accessor(self, node):
        class_node = node.parent
        if not isinstance(class_node, nodes.ClassDef) or not _is_subtype(
            class_node, PARAMETERIZABLE_QNAME
        ):
            return
        parsed = _parse_accessor(node.name)
        if parsed is None:
            return
        accessor_type, accessor_name = parsed
        parameters = _all_parameter_names(class_node)
        parameter_name = _accessor_parameter(accessor_name, parameters)
        if parameter_name is None:
            # Private helpers and abstract APIs may intentionally use the same
            # prefix. Only report a likely misspelling of a known parameter.
            close_parameters = get_close_matches(accessor_name, parameters, n=1, cutoff=0.75)
            if close_parameters:
                self.add_message(
                    "parameter-accessor-without-parameter",
                    node=node,
                    args=(node.name, close_parameters[0]),
                )
            return

        if not isinstance(node, nodes.AsyncFunctionDef):
            self.add_message("parameter-accessor-must-be-async", node=node, args=node.name)

        expected_count = 2 if accessor_type == "set" else 1
        positional = [*node.args.posonlyargs, *node.args.args]
        if (
            len(positional) != expected_count
            or node.args.vararg
            or node.args.kwarg
            or node.args.kwonlyargs
        ):
            expected = "(self, value)" if accessor_type == "set" else "(self)"
            self.add_message(
                "parameter-accessor-signature",
                node=node,
                args=(node.name, expected),
            )

    @staticmethod
    def _is_super_ainit_call(node):
        function = node.func
        return (
            isinstance(function, nodes.Attribute)
            and function.attrname == "__ainit__"
            and isinstance(function.expr, nodes.Call)
            and isinstance(function.expr.func, nodes.Name)
            and function.expr.func.name == "super"
        )

    @staticmethod
    def _requires_super_call(class_node):
        return (
            class_node.qname() != ASYNC_OBJECT_QNAME
            and _is_subtype(class_node, ASYNC_OBJECT_QNAME)
        )


def _parse_accessor(method_name):
    """Return accessor type and parameter-like suffix for an internal accessor."""
    for prefix, accessor_type in (
        ("_get_target_", "get_target"),
        ("_get_", "get"),
        ("_set_", "set"),
    ):
        if method_name.startswith(prefix) and len(method_name) > len(prefix):
            return accessor_type, method_name[len(prefix):]
    return None


def _accessor_parameter(accessor_name, parameters):
    """Find the parameter serviced by an accessor suffix."""
    if accessor_name in parameters:
        return accessor_name
    for parameter_name in parameters:
        if any(accessor_name == parameter_name + suffix for suffix in LIMIT_ACCESSOR_SUFFIXES):
            return parameter_name
    return None


def _all_parameter_names(class_node):
    """Return parameter names declared on a class or one of its ancestors."""
    names = set(_parameter_names(class_node))
    try:
        ancestors = class_node.ancestors()
    except astroid.AstroidError:
        return names
    for ancestor in ancestors:
        names.update(_parameter_names(ancestor))
    return names


def _is_subtype(class_node, qualified_name):
    """Return whether *class_node* inherits from *qualified_name*."""
    try:
        return class_node.is_subtype_of(qualified_name)
    except astroid.AstroidError:
        return False


def _is_parameter_assignment(assignments):
    """Return whether one of *assignments* creates a Parameter instance."""
    for assignment in assignments:
        inferred = safe_infer(assignment)
        if isinstance(inferred, astroid.Instance) and _is_subtype(
            inferred._proxied,  # pylint: disable=protected-access
            PARAMETER_QNAME,
        ):
            return True
    return False


def _parameter_names(class_node):
    """Yield parameters declared directly on *class_node*."""
    for name, definitions in tuple(class_node.locals.items()):
        for definition in definitions:
            if isinstance(definition, nodes.AssignName):
                try:
                    is_parameter = _is_parameter_assignment(definition.assigned_stmts())
                except astroid.AstroidError:
                    is_parameter = False
            elif isinstance(definition, (nodes.FunctionDef, nodes.AsyncFunctionDef)):
                is_parameter = _has_quantity_decorator(definition)
            else:
                is_parameter = False
            if is_parameter:
                yield name
                break


def _has_quantity_decorator(function_node):
    """Return whether *function_node* is decorated with ``quantity``."""
    if function_node.decorators is None:
        return False
    for decorator in function_node.decorators.nodes:
        decorated = decorator.func if isinstance(decorator, nodes.Call) else decorator
        inferred = safe_infer(decorated)
        if inferred is not None and inferred.qname() == QUANTITY_DECORATOR_QNAME:
            return True
    return False


def _method(name, arguments):
    """Build an awaitable method with the public runtime signature."""
    method = astroid.extract_node(
        f"async def {name}(self, {arguments}):\n"
        f'    """Dynamically installed Concert parameter method."""\n'
        "    return None\n"
    )
    return method


def _add_method(class_node, name, arguments):
    """Add a synthetic method unless the class defines an override."""
    if name in class_node.locals:
        return
    method = _method(name, arguments)
    method.parent = class_node
    class_node.locals[name] = [method]


def transform_parameterizable(class_node):
    """Expose methods installed for statically declared parameters."""
    if not _is_subtype(class_node, PARAMETERIZABLE_QNAME):
        return

    for parameter_name in _parameter_names(class_node):
        _add_method(class_node, f"get_{parameter_name}", "wait_on=None")
        _add_method(
            class_node,
            f"set_{parameter_name}",
            "parameter_value, wait_on=None",
        )
        _add_method(class_node, f"get_target_{parameter_name}", "wait_on=None")


def register(linter: "PyLinter") -> None:
    """Register Concert's Astroid transform with Pylint."""
    astroid.MANAGER.register_transform(nodes.ClassDef, transform_parameterizable)
    linter.register_checker(AsyncInitSignatureChecker(linter))
