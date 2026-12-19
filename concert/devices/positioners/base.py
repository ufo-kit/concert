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
from concert.devices.motors.base import LinearMotor, RotationMotor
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


class DofMotorContext:
    """Async context manager for temporary DOF motor access.

    On entry it obtains a temporary :class:`LinearMotor` or
    :class:`RotationMotor` for the selected DOF via
    :meth:`.Positioner.get_dof_motor`.  On exit the DOF reservation is
    released (when *lock* is true) and the temporary motor is invalidated.
    """

    def __init__(self, positioner, dof, *, lock=True):
        self.positioner = positioner
        self.dof = dof
        self.motor = None
        self.lock = lock

    async def __aenter__(self):
        self.motor = await self.positioner.get_dof_motor(self.dof, lock=self.lock)
        return self.motor

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.lock:
            await self.positioner.release_dof_motor(self.dof)
        elif self.motor is not None:
            self.motor._is_valid = False
        return False


class _DofMotorMixin:
    """Mixin implementing a temporary motor view onto one positioner DOF.

    The mixin relies on the concrete motor class (``LinearMotor`` or
    ``RotationMotor``) for the standardized position quantity and unit
    handling.  Position reads and writes are forwarded to the owning
    positioner's DOF parameter, and state is taken from the positioner.
    """

    async def __ainit__(self, *, positioner, dof, lock=True, **kwargs):
        await super().__ainit__(**kwargs)
        self._is_valid = True
        self._positioner = positioner
        self._dof = dof
        self._lock = lock

    async def _get_state(self):
        return await self._positioner.get_state()

    async def _home(self):
        pass

    async def _stop(self):
        stop = getattr(self._positioner, '_stop', None)
        if stop is not None:
            await stop()
        else:
            await self._positioner._emergency_stop()

    def _check_valid(self):
        if not self._is_valid:
            raise RuntimeError(
                f"Motor for DOF '{self._dof}' has been released and is no longer valid"
            )

    async def _get_position(self):
        self._check_valid()
        return await self._positioner[self._dof].get()

    async def _set_position(self, position):
        self._check_valid()
        await self._positioner[self._dof].set(position)

    def __del__(self):
        """Best-effort release if the motor is garbage-collected while locked."""
        try:
            if (getattr(self, '_lock', False) and getattr(self, '_is_valid', False)
                    and self._positioner._locked_dof == self._dof):
                self._is_valid = False
                self._positioner._release_dof_locks_sync(self._dof)
        except Exception:
            pass


class _DofLinearMotor(_DofMotorMixin, LinearMotor):
    """Temporary :class:`LinearMotor` view onto a positioner DOF."""


class _DofRotationMotor(_DofMotorMixin, RotationMotor):
    """Temporary :class:`RotationMotor` view onto a positioner DOF."""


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
        self._dof_locks = {name: asyncio.Lock() for name in specs}
        self._dof_lock_guard = asyncio.Lock()
        self._locked_dof = None
        self._active_motor = None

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

        if self._locked_dof is not None and self._locked_dof != dof:
            raise RuntimeError(
                f"Cannot set {dof}: DOF '{self._locked_dof}' is currently locked"
            )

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

    def _release_dof_locks_sync(self, dof):
        """Release the reservation for *dof* without requiring a running loop."""
        for other_dof, lock in self._dof_locks.items():
            if other_dof != dof and lock.locked():
                lock.release()
        self._locked_dof = None
        self._active_motor = None

    async def get_dof_motor(self, dof, *, lock=True):
        """Get a temporary motor view for a single DOF.

        The returned object is a :class:`LinearMotor` for length DOFs or a
        :class:`RotationMotor` for angular DOFs.  Its position is forwarded to
        the corresponding positioner DOF parameter, so reading and writing it
        reads or moves that DOF.

        With *lock* true (the default), this DOF is reserved exclusively:
        attempts to move any other DOF raise a :class:`RuntimeError` until
        :meth:`.release_dof_motor` or the context manager releases it.  With
        *lock* false, the motor is independent and reserves no DOF; movement
        still goes through the positioner's normal validation and motion
        locking.

        Args:
            dof: Name of a configured DOF.
            lock: Reserve this DOF exclusively.

        Returns:
            A temporary :class:`LinearMotor` or :class:`RotationMotor`.

        Raises:
            ValueError: If *dof* is not configured.
            RuntimeError: If another DOF is already locked.
        """
        if dof not in self._dof_specs:
            raise ValueError(
                f"Invalid DOF: {dof}. Must be one of: {', '.join(self._dof_names)}"
            )

        if lock:
            # Serialize reservation attempts so two concurrent callers cannot
            # both observe an unlocked positioner and reserve different DOFs.
            async with self._dof_lock_guard:
                if self._locked_dof is not None:
                    raise RuntimeError(
                        f"DOF '{self._locked_dof}' is already locked. "
                        "Release it first with release_dof_motor()"
                    )
                acquired = []
                try:
                    for other_dof in self._dof_names:
                        if other_dof != dof:
                            await self._dof_locks[other_dof].acquire()
                            acquired.append(other_dof)
                    self._locked_dof = dof
                except BaseException:
                    # Do not leak partially acquired reservation locks when
                    # cancelled while waiting for another DOF lock.
                    for other_dof in acquired:
                        self._dof_locks[other_dof].release()
                    raise

        unit = self.get_dof_unit(dof)
        motor_class = (
            _DofRotationMotor
            if unit.is_compatible_with(q.rad)
            else _DofLinearMotor
        )

        try:
            motor = await motor_class(positioner=self, dof=dof, lock=lock)
        except Exception:
            if lock:
                self._release_dof_locks_sync(dof)
            raise

        if lock:
            self._active_motor = motor
        return motor

    async def release_dof_motor(self, dof=None):
        """Release a temporary DOF motor and its exclusive DOF reservation.

        Args:
            dof: Optional DOF name.  If given, it must match the currently
                locked DOF.  If ``None``, the currently locked DOF is released.

        Raises:
            RuntimeError: If no DOF is locked or *dof* does not match.
        """
        if self._locked_dof is None:
            raise RuntimeError("No DOF is currently locked")

        if dof is not None and dof != self._locked_dof:
            raise RuntimeError(
                f"Expected to release '{self._locked_dof}', but got '{dof}'"
            )

        dof = self._locked_dof
        if self._active_motor is not None:
            self._active_motor._is_valid = False
        self._release_dof_locks_sync(dof)

    def dof_motor_context(self, dof, *, lock=True):
        """Return an async context manager for temporary DOF motor access.

        Example::

            async with positioner.dof_motor_context('x') as motor:
                await motor.set_position(100 * q.mm)

        Locks and the temporary motor are automatically released on exit.
        """
        return DofMotorContext(self, dof, lock=lock)
