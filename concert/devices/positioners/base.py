"""
Abstract base class for positioners with an arbitrary set of degrees of freedom.

A positioner is not necessarily a collection of independent axes.  Devices
with parallel kinematics, such as a hexapod, couple all degrees of freedom
(DOFs) together.  The :class:`.Positioner` therefore only deals with named
DOFs and delegates the actual hardware access to subclasses.

DOFs can be defined either as a mapping on the class::

    class Hexapod(Positioner):
        dofs = {
            'x': q.mm,
            'y': q.mm,
            'z': q.mm,
            'rx': q.deg,
            'ry': q.deg,
            'rz': q.deg,
        }

or passed to the constructor as ``dofs=...``.  A DOF specification can be a
unit, a :class:`concert.base.Quantity`, or a dictionary with ``unit``,
``lower``, ``upper`` and ``help`` keys.  Subclasses may also declare DOFs as
regular class-level :class:`concert.base.Quantity` attributes; if neither
``dofs`` nor a class-level ``dofs`` attribute is present, all quantity
attributes declared by the subclass are used as DOFs.

For every DOF a quantity parameter with the DOF name is installed.  Reading it
returns the current measured position, writing it moves the positioner to the
given absolute position, and ``get_target_<dof>()`` returns the current
target.  Multi-DOF movements are performed with :meth:`.move_absolute` and
:meth:`.move_relative`::

    await positioner.move_absolute(x=1 * q.mm, rz=5 * q.deg)
    await positioner.move_relative(y=-2 * q.mm)

Subclasses implement the low-level hooks :meth:`._get_dof_position`,
:meth:`._write_target` and :meth:`._move_to_target`.  The base class handles
DOF validation, units, locks, target bookkeeping and safe sequential ordering
of validation before any target is written.

Each positioner exposes an ``is_at_target`` parameter and a ``state`` state
parameter.  The default state is ``'standby'``; subclasses with hardware state
reporting should implement ``_get_state``.  Positioner subclasses can override
:meth:`._validate_position` to add device-specific limit checks.
"""
import asyncio
from abc import abstractmethod
from collections.abc import Mapping

from concert.base import (
    LockError,
    Parameter,
    Quantity,
    SoftLimitError,
    State,
    UnitError,
)
from concert.coroutines.base import background
from concert.devices.base import Device
from concert.quantities import q


class PositionerError(Exception):
    """Raised for positioning errors and invalid DOF access."""
    pass


class MovementError(PositionerError):
    """Raised when a movement fails.

    ``errors`` contains the original movement errors and ``rollback_errors``
    contains any errors encountered while trying to recover.
    """

    def __init__(self, message, *, errors=None, rollback_errors=None):
        super().__init__(message)
        self.errors = list(errors or [])
        self.rollback_errors = list(rollback_errors or [])


class DofSpec:
    """Description of one degree of freedom.

    Stores the unit exposed by the DOF parameter, optional static soft limits
    and an optional help text.  :meth:`.to_quantity` creates the corresponding
    :class:`~concert.base.Quantity` parameter.
    """

    def __init__(self, unit, *, lower=None, upper=None, help=None):
        self.unit = unit
        self.lower = lower
        self.upper = upper
        self.help = help

    def to_quantity(self, name):
        """Create a quantity parameter for the DOF called *name*."""
        return Quantity(
            self.unit,
            lower=self.lower,
            upper=self.upper,
            help=self.help if self.help is not None else f"Position of DOF '{name}'",
        )


def _unit_from_spec(spec):
    """Extract a unit from a unit, quantity, or string unit specification."""
    if isinstance(spec, str):
        unit = getattr(q, spec, None)
        if unit is None:
            unit = q.parse_units(spec)
        return unit

    # Pint quantities have a ``units`` attribute, units themselves do not.
    if hasattr(spec, 'units'):
        return spec.units

    return spec


def _to_dof_spec(spec):
    """Normalize a DOF specification to a :class:`.DofSpec`."""
    if isinstance(spec, DofSpec):
        return spec

    if isinstance(spec, Quantity):
        return DofSpec(
            spec.unit,
            lower=spec.lower,
            upper=spec.upper,
            help=spec.help,
        )

    if isinstance(spec, Mapping):
        if 'unit' in spec:
            raw_unit = spec['unit']
        elif 'units' in spec:
            raw_unit = spec['units']
        else:
            raise PositionerError("DOF specification mapping requires a 'unit' key")

        return DofSpec(
            _unit_from_spec(raw_unit),
            lower=spec.get('lower'),
            upper=spec.get('upper'),
            help=spec.get('help'),
        )

    if spec is None:
        raise PositionerError("DOF specification must not be None")

    return DofSpec(_unit_from_spec(spec))


class Positioner(Device):
    """Abstract base class for positioners with arbitrary DOFs.

    Subclasses implement :meth:`._get_dof_position`, :meth:`._write_target`,
    and :meth:`._move_to_target`.  Optionally they can override
    :meth:`._get_dof_target` and :meth:`._get_is_at_target`.
    """

    is_at_target = Parameter(help="Whether the positioner is at its target position")
    state = State(default='standby', help="Combined device state")

    #: Optional class-level DOF definition.  See the module documentation.
    dofs = None

    async def __ainit__(self, *, dofs=None, **kwargs):
        """Initialize DOF parameters and movement state.

        *dofs* optionally overrides the class-level DOF definition.  For every
        configured DOF, generic getter/setter/target accessors are installed
        unless the subclass provides explicit per-DOF methods.  DOFs that are
        not declared as class-level quantities are installed dynamically.
        """
        self._motion_lock = asyncio.Lock()
        specs = self._collect_dof_specs(dofs)
        self._dof_names = tuple(specs)
        self._dof_specs = specs

        dynamic_params = {}
        for name, spec in specs.items():
            existing = self._find_class_quantity(name)

            if existing is None:
                dynamic_params[name] = spec.to_quantity(name)

            # Install generic accessors unless the subclass explicitly
            # implements them itself.  Using instance attributes here keeps
            # the closures tied to this instance's DOF set.
            if not hasattr(type(self), f'_get_{name}'):
                setattr(self, f'_get_{name}', self._make_getter(name))
            if not hasattr(type(self), f'_set_{name}'):
                setattr(self, f'_set_{name}', self._make_setter(name))
            if not hasattr(type(self), f'_get_target_{name}'):
                setattr(self, f'_get_target_{name}', self._make_target_getter(name))

        await super().__ainit__(**kwargs)

        if dynamic_params:
            self._install_dynamic_parameters(dynamic_params)

    def _install_dynamic_parameters(self, params):
        """Install DOF parameters discovered at runtime.

        Unlike the generic :meth:`Parameterizable.install_parameters`, this
        creates a per-instance subclass of the current class.  This preserves
        inheritance (``isinstance`` checks and zero-argument ``super()`` calls
        in subclass hooks keep working) while still exposing the dynamic DOF
        parameters as attributes on the instance's class.
        """
        for name, param in params.items():
            param.name = name

        new_class = type(self.__class__.__name__, (self.__class__,), dict(params))
        self.__class__ = new_class

        for param in params.values():
            self._install_parameter(param)

    @classmethod
    def _find_class_quantity(cls, name):
        """Find a class-level quantity declared before :class:`.Positioner`."""
        for base_cls in cls.__mro__:
            if base_cls is Positioner:
                break
            attr = base_cls.__dict__.get(name)
            if isinstance(attr, Quantity):
                return attr
        return None

    @classmethod
    def _discover_dofs(cls):
        """Discover class-level quantity attributes as DOFs."""
        discovered = {}
        for base_cls in cls.__mro__:
            if base_cls is Positioner:
                break
            for name, attr in base_cls.__dict__.items():
                if isinstance(attr, Quantity) and name not in discovered:
                    discovered[name] = attr
        return discovered

    @classmethod
    def _collect_dof_specs(cls, dofs):
        """Normalize the DOF configuration of this positioner into specs.

        Output order defines ``dof_names``.  Explicit constructor *dofs* take
        precedence over a class-level ``dofs`` attribute; if neither is given,
        class-level quantity attributes of the subclass are discovered.  DOF
        names that correspond to existing class-level quantities reuse those
        quantity definitions (including their units and limits).
        """
        configured = dofs if dofs is not None else getattr(cls, 'dofs', None)
        if configured is None:
            configured = cls._discover_dofs()

        if isinstance(configured, Mapping):
            items = list(configured.items())
        else:
            items = []
            for entry in configured:
                if isinstance(entry, str):
                    items.append((entry, None))
                elif isinstance(entry, (tuple, list)) and len(entry) == 2:
                    items.append((entry[0], entry[1]))
                else:
                    raise PositionerError(
                        f"Invalid DOF definition {entry!r}; expected a name or a (name, spec) pair"
                    )

        specs = {}
        for name, spec in items:
            existing = cls._find_class_quantity(name)
            if existing is not None:
                specs[name] = _to_dof_spec(existing)
            else:
                specs[name] = _to_dof_spec(spec)
        return specs

    def _make_getter(self, name):
        """Create a closure returning the measured position of DOF *name*."""
        async def getter():
            return await self._get_dof_position(name)
        return getter

    def _make_setter(self, name):
        """Create a closure moving DOF *name* to an absolute value."""
        async def setter(value):
            await self._move_to_position({name: value}, relative=False)
        return setter

    def _make_target_getter(self, name):
        """Create a closure returning the target position of DOF *name*."""
        async def getter():
            return await self._get_dof_target(name)
        return getter

    @property
    def dof_names(self):
        """Tuple of the configured DOF names."""
        return self._dof_names

    def get_dof_unit(self, dof):
        """Return the unit configured for *dof*."""
        if dof not in self._dof_specs:
            raise PositionerError(f"Unknown degree of freedom: {dof}")
        parameter = self[dof]
        return parameter.unit

    @abstractmethod
    async def _get_dof_position(self, dof):
        """Return the current measured position of *dof* as a quantity."""
        raise NotImplementedError

    async def _get_dof_target(self, dof):
        """Return the current target position of *dof* as a quantity.

        The default assumes that the device has no separate target and uses the
        current position.
        """
        return await self._get_dof_position(dof)

    @abstractmethod
    async def _write_target(self, dof, value):
        """Stage the target *value* for *dof* without starting a movement."""
        raise NotImplementedError

    @abstractmethod
    async def _move_to_target(self):
        """Start moving to the staged targets and wait until movement is done."""
        raise NotImplementedError

    async def _get_is_at_target(self):
        """Return whether the device has reached its staged target."""
        return True

    async def _assert_at_target(self):
        """Raise :class:`.PositionerError` if the last target was not reached."""
        if not await self.get_is_at_target():
            raise PositionerError(
                "Cannot move to position: positioner is not at its target position"
            )

    async def _convert_input_value(self, dof, value):
        """Hook for subclasses to convert special input values (e.g. pixels).

        Called for absolute positions and relative deltas before unit
        validation.  The default returns *value* unchanged.
        """
        return value

    async def _validate_position(self, dof, value):
        """Validate and convert a target value for *dof*.

        Checks that the DOF exists, its parameter is not locked, the value has
        a compatible unit, and that the converted value lies within the DOF's
        lower and upper soft limits.  Subclasses may override this to add
        device-specific checks; the base movement code validates all requested
        DOFs before writing any targets.
        """
        if dof not in self._dof_specs:
            raise PositionerError(f"Unknown degree of freedom: {dof}")

        parameter = self[dof]
        if parameter.locked:
            raise LockError(f"Parameter '{dof}' is locked for writing")

        if value is None:
            return None

        unit = parameter.unit
        if not unit.is_compatible_with(value):
            raise UnitError(f"{dof} can only receive values of unit {unit}")

        converted = value.to(unit)
        lower = await parameter.get_lower()
        upper = await parameter.get_upper()
        if (lower is not None and converted < lower) or (
                upper is not None and converted > upper):
            raise SoftLimitError(
                f"{converted} is out of range [{lower}, {upper}]"
            )
        return converted

    async def get_position_as_dict(self):
        """Return the measured position of all DOFs as a dictionary."""
        return {
            name: await self[name].get()
            for name in self._dof_names
        }

    async def get_target_as_dict(self):
        """Return the target position of all DOFs as a dictionary."""
        return {
            name: await self[name].get_target()
            for name in self._dof_names
        }

    async def _move_to_position(self, positions, *, relative=False):
        """Validate and execute an absolute or relative movement.

        *positions* maps DOF names to values (or deltas when *relative* is
        true); ``None`` entries are ignored.  Relative values are added to the
        current targets.  All resulting absolute values are validated before
        any target is written.  Serialized by the internal motion lock, and
        movement only starts when the positioner reports being at target.
        """
        positions = {
            dof: value for dof, value in positions.items()
            if value is not None
        }
        for dof in positions:
            if dof not in self._dof_specs:
                raise PositionerError(f"Unknown degree of freedom: {dof}")

        async with self._motion_lock:
            await self._assert_at_target()

            if relative:
                targets = await self.get_target_as_dict()
                absolute = {}
                for dof, delta in positions.items():
                    parameter = self[dof]
                    if parameter.locked:
                        raise LockError(f"Parameter '{dof}' is locked for writing")
                    delta = await self._convert_input_value(dof, delta)
                    if not parameter.unit.is_compatible_with(delta):
                        raise UnitError(
                            f"{dof} can only receive values of unit {parameter.unit}"
                        )
                    absolute[dof] = targets[dof] + delta.to(parameter.unit)
                positions = absolute
            else:
                positions = {
                    dof: await self._convert_input_value(dof, value)
                    for dof, value in positions.items()
                }

            # Validate every coordinate before changing any hardware target.
            validated = {}
            for dof, value in positions.items():
                validated[dof] = await self._validate_position(dof, value)

            for dof, value in validated.items():
                if value is not None:
                    await self._write_target(dof, value)

            await self._move_to_target()

    @background
    async def move_absolute(self, **positions):
        """Move the specified DOFs to absolute *positions*.

        DOFs that are not given remain at their current target.
        """
        await self._move_to_position(positions, relative=False)

    @background
    async def move_to_position(self, **positions):
        """Alias for :meth:`.move_absolute`."""
        await self._move_to_position(positions, relative=False)

    @background
    async def move_relative(self, **deltas):
        """Move the specified DOFs by *deltas* relative to their targets.

        DOFs that are not given are left unchanged.
        """
        await self._move_to_position(deltas, relative=True)
