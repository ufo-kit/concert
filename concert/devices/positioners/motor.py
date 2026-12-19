"""Positioner backed by individual concert motors.

This module provides :class:`.MotorPositioner`, which adapts a collection of
:class:`~concert.devices.motors.base.LinearMotor` and
:class:`~concert.devices.motors.base.RotationMotor` devices to the abstract
:class:`~concert.devices.positioners.base.Positioner` interface.
"""
import asyncio
from collections.abc import Mapping

from concert.base import SoftLimitError
from concert.devices.motors.base import LinearMotor, RotationMotor
from concert.devices.positioners import base
from concert.quantities import q


_ON_FAILURE_CHOICES = ('rollback', 'stop')
_STATE_PRIORITY = ('fault', 'error', 'hard-limit', 'disabled', 'moving', 'unknown')


class MotorDof:
    """Configuration of one DOF driven by a concert motor.

    *motor* must be a :class:`LinearMotor` or :class:`RotationMotor`.
    *direction* (±1 by default) flips the sign between the positioner's DOF
    coordinate and the motor position.  *unit* defaults to ``mm`` for linear
    motors and ``deg`` for rotation motors.  *lower* and *upper* are optional
    soft limits in the DOF's coordinate system.
    """

    def __init__(self, motor, *, direction=1, unit=None, lower=None, upper=None, help=None):
        if not isinstance(motor, (LinearMotor, RotationMotor)):
            raise TypeError(
                "MotorDof requires a LinearMotor or RotationMotor, "
                f"got {type(motor).__name__}"
            )

        if unit is None:
            unit = q.deg if isinstance(motor, RotationMotor) else q.mm

        self.motor = motor
        self.direction = direction
        self.unit = unit
        self.lower = lower
        self.upper = upper
        self.help = help


def _normalize_dof_options(name, value):
    """Normalize a single DOF motor definition to a :class:`.MotorDof`.

    Accepted forms are a :class:`.MotorDof`, a motor instance, a mapping with
    a ``motor`` key plus :class:`.MotorDof` keyword arguments, or a
    ``(motor, direction)`` pair.
    """
    if isinstance(value, MotorDof):
        return value

    if isinstance(value, (LinearMotor, RotationMotor)):
        return MotorDof(value)

    if isinstance(value, Mapping):
        options = dict(value)
        motor = options.pop('motor', None)
        if motor is None:
            raise base.PositionerError(
                f"Motor definition for DOF '{name}' requires a 'motor' key"
            )
        try:
            return MotorDof(motor, **options)
        except TypeError as error:
            raise base.PositionerError(
                f"Invalid motor definition for DOF '{name}': {error}"
            ) from error

    if isinstance(value, (tuple, list)) and len(value) == 2:
        motor, direction = value
        return MotorDof(motor, direction=direction)

    raise base.PositionerError(
        f"Invalid motor definition for DOF '{name}': {value!r}"
    )


class MotorPositioner(base.Positioner):
    """Positioner whose DOFs are driven by concert linear or rotation motors.

    *motors* maps DOF names to motors::

        positioner = await MotorPositioner(motors={
            'x': await LinearMotor(),
            'y': await LinearMotor(),
            'rz': await RotationMotor(),
        })

    A DOF value can also be a :class:`.MotorDof` for configuring direction,
    unit and limits, or a mapping with a ``motor`` key and the corresponding
    :class:`.MotorDof` keyword arguments.  A ``(motor, direction)`` tuple is
    accepted as shorthand::

        positioner = await MotorPositioner(motors={
            'y': (await LinearMotor(), -1),
            'rz': RotationMotor(...),
        })

    Before any motor starts moving, all requested target values are validated
    against:

    * unit compatibility and parameter locks,
    * the configured DOF soft limits,
    * the soft limits of each underlying motor's ``position`` quantity,
      converted to motor coordinates including the DOF direction.

    A validation failure therefore leaves every motor untouched.

    All DOFs move in parallel.  If one motor fails, all motors are stopped
    first.  With ``on_failure='rollback'`` (the default) the moved DOFs are
    then moved back to their measured positions from before the movement.
    With ``on_failure='stop'`` they are left stopped.  In both cases target
    tracking is synchronized with the resulting measured positions and a
    :class:`.MovementError` is raised.

    The combined ``state`` reflects the states of all motors.  Error states
    take precedence over ``disabled``, which takes precedence over ``moving``.
    """

    async def __ainit__(self, *, motors, on_failure='rollback', **kwargs):
        """Initialize the positioner from *motors*.

        *motors* maps DOF names to motor instances or DOF configurations.  The
        resulting DOF parameters are installed on the positioner and the
        internal target tracking is initialized from the current measured
        motor positions.
        """
        if on_failure not in _ON_FAILURE_CHOICES:
            raise ValueError(
                f"on_failure must be one of {_ON_FAILURE_CHOICES}, got {on_failure!r}"
            )

        if isinstance(motors, Mapping):
            items = list(motors.items())
        else:
            items = list(motors)

        if not items:
            raise base.PositionerError("MotorPositioner requires at least one motor")

        self._motors = {}
        self._directions = {}
        self._motor_units = {}
        dofs = {}

        for name, value in items:
            dof = _normalize_dof_options(name, value)
            self._motors[name] = dof.motor
            self._directions[name] = dof.direction
            self._motor_units[name] = (
                q.deg if isinstance(dof.motor, RotationMotor) else q.mm
            )
            dofs[name] = {
                'unit': dof.unit,
                'lower': dof.lower,
                'upper': dof.upper,
                'help': dof.help,
            }

        self._on_failure = on_failure
        self._targets = {}
        self._staged_targets = {}
        self._pending_dofs = set()

        await super().__ainit__(dofs=dofs, **kwargs)
        self._targets = await self.get_position_as_dict()

    def _unique_motors(self):
        """Return each distinct motor instance once, preserving order."""
        return list({id(motor): motor for motor in self._motors.values()}.values())

    def _to_motor_position(self, dof, value):
        """Convert a DOF-coordinate quantity to the motor's coordinate and unit."""
        return (value * self._directions[dof]).to(self._motor_units[dof])

    async def _command_dof(self, dof, value):
        """Command the motor for *dof* to the absolute DOF position *value*."""
        motor_position = self._to_motor_position(dof, value)
        await self._motors[dof].set_position(motor_position)

    async def _validate_position(self, dof, value):
        """Validate *value* against DOF limits and the motor's position limits.

        The base class validation checks unit compatibility, locks and the DOF
        soft limits.  This override additionally converts the target to motor
        coordinates and validates it against the lower/upper soft limits of
        the underlying motor's ``position`` parameter.  The base class calls
        this for every requested DOF before writing any target, so no motor is
        moved if any DOF target is out of range.
        """
        value = await super()._validate_position(dof, value)
        if value is None:
            return None

        motor = self._motors[dof]
        position_parameter = motor['position']
        motor_position = self._to_motor_position(dof, value).to(position_parameter.unit)
        lower = await position_parameter.get_lower()
        upper = await position_parameter.get_upper()
        if (lower is not None and motor_position < lower) or (
                upper is not None and motor_position > upper):
            raise SoftLimitError(
                f"Target {value} for DOF '{dof}' corresponds to motor position "
                f"{motor_position} outside [{lower}, {upper}]"
            )
        return value

    async def _get_dof_position(self, dof):
        """Read the motor's measured position and convert it to DOF coordinates."""
        motor = self._motors[dof]
        position = await motor.get_position()
        unit = self[dof].unit
        return (position.to(self._motor_units[dof]) * self._directions[dof]).to(unit)

    async def _get_dof_target(self, dof):
        """Return the last successfully committed target for *dof*."""
        return self._targets[dof]

    async def _write_target(self, dof, value):
        """Stage a target for *dof* without commanding the motor yet.

        Staged targets are kept separate from committed targets so a failed
        movement cannot leave the reported target at an unreached position.
        """
        self._staged_targets[dof] = value
        self._pending_dofs.add(dof)

    async def _get_state(self):
        """Compute the combined state of all underlying motors.

        All motor states are queried concurrently.  A query failure or a
        missing state counts as ``'unknown'``.  If all motors report the same
        state, that state is returned.  Otherwise the first matching state in
        the priority list ``fault``, ``error``, ``hard-limit``, ``disabled``,
        ``moving``, ``unknown`` wins.  Any other non-standby custom state is
        returned if no known priority state applies, and ``'standby'`` is the
        fallback.
        """
        motors = self._unique_motors()
        results = await asyncio.gather(
            *(motor.get_state() for motor in motors),
            return_exceptions=True,
        )

        states = [
            'unknown' if isinstance(result, BaseException) or result is None else result
            for result in results
        ]
        if not states:
            return 'standby'
        if all(state == states[0] for state in states):
            return states[0]

        for state in _STATE_PRIORITY:
            if state in states:
                return state

        for state in states:
            if state != 'standby':
                return state
        return 'standby'

    async def _stop_motors(self):
        """Stop all currently moving motors and return any errors encountered.

        Motors that are not in the ``'moving'`` state are left untouched.  All
        motors are handled concurrently; individual errors are collected so
        one failing stop does not prevent stopping the remaining motors.
        """
        errors = []

        async def stop_one(motor):
            try:
                state = await motor.get_state()
            except Exception as error:
                errors.append(error)
                return

            if state != 'moving':
                return

            try:
                await motor.stop()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                errors.append(error)

        await asyncio.gather(*(stop_one(motor) for motor in self._unique_motors()))
        return errors

    async def _sync_targets_with_measured(self, dofs, fallback=None):
        """Synchronize committed targets for *dofs* with measured positions.

        If a measured position cannot be read, *fallback* is used when it
        contains that DOF.  This keeps relative movements after a failure
        relative to the actual device state where possible.
        """
        for dof in dofs:
            try:
                self._targets[dof] = await self._get_dof_position(dof)
            except Exception:
                if fallback is not None and dof in fallback:
                    self._targets[dof] = fallback[dof]

    async def _rollback(self, pending, previous_positions):
        """Move all *pending* DOFs back to *previous_positions*.

        Rollback attempts run concurrently and are best-effort: every error is
        collected and returned as ``(dof, error)`` pairs.  If a rollback fails,
        any remaining motion is stopped again.
        """
        results = await asyncio.gather(
            *(self._command_dof(dof, previous_positions[dof]) for dof in pending),
            return_exceptions=True,
        )
        errors = []
        for dof, result in zip(pending, results):
            if isinstance(result, BaseException):
                errors.append((dof, result))
        if errors:
            stop_errors = await self._stop_motors()
            errors.extend((None, error) for error in stop_errors)
        return errors

    async def _handle_failed_move(self, pending, previous_positions, errors):
        """Stop, optionally roll back, resynchronize targets and raise.

        *errors* contains the original movement failures as ``(dof, error)``
        pairs.  All pending DOFs are removed from staging, committed targets
        are restored/synchronized, and a :class:`.MovementError` is raised with
        both original and rollback errors.
        """
        stop_errors = await self._stop_motors()
        errors.extend((None, error) for error in stop_errors)

        rollback_errors = []
        if self._on_failure == 'rollback':
            rollback_errors = await self._rollback(pending, previous_positions)

        if self._on_failure == 'rollback' and not rollback_errors:
            for dof in pending:
                self._targets[dof] = previous_positions[dof]
        else:
            await self._sync_targets_with_measured(
                pending, fallback=previous_positions
            )

        for dof in pending:
            self._staged_targets.pop(dof, None)
        self._pending_dofs.difference_update(pending)

        details = '; '.join(
            f"{dof}: {error!r}" if dof is not None else repr(error)
            for dof, error in errors
        )
        message = f"Movement failed: {details}"
        if rollback_errors:
            rollback_details = '; '.join(
                f"{dof}: {error!r}" if dof is not None else repr(error)
                for dof, error in rollback_errors
            )
            message += f"; rollback failed: {rollback_details}"

        raise base.MovementError(
            message,
            errors=errors,
            rollback_errors=rollback_errors,
        )

    async def _move_to_target(self):
        """Move all staged DOFs in parallel with failure recovery.

        Measured positions of the affected DOFs are snapshotted before any
        motor is commanded.  The movement tasks are awaited with
        ``FIRST_EXCEPTION`` so that a failure stops all still-running motors
        before recovery starts.  Targets are committed only if every task
        succeeds; otherwise :meth:`._handle_failed_move` stops, optionally
        rolls back, resynchronizes targets and raises :class:`.MovementError`.
        Cancellation also stops the motors and resynchronizes targets.
        """
        pending = {
            dof: self._staged_targets[dof] for dof in self._pending_dofs
        }
        self._pending_dofs.clear()

        if not pending:
            return

        previous_positions = {
            dof: await self._get_dof_position(dof) for dof in pending
        }

        tasks = {
            asyncio.create_task(self._command_dof(dof, target)): dof
            for dof, target in pending.items()
        }

        try:
            done, still_pending = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_EXCEPTION
            )
        except asyncio.CancelledError:
            await self._stop_motors()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self._sync_targets_with_measured(
                pending, fallback=previous_positions
            )
            for dof in pending:
                self._staged_targets.pop(dof, None)
            raise

        errors = []
        for task in done:
            if task.cancelled():
                errors.append((tasks[task], asyncio.CancelledError()))
                continue
            error = task.exception()
            if error is not None:
                errors.append((tasks[task], error))

        if still_pending or errors:
            # Stop all motors before waiting for the remaining tasks so they
            # cannot keep moving while recovery is being prepared.
            if still_pending:
                await self._stop_motors()
                results = await asyncio.gather(
                    *still_pending, return_exceptions=True
                )
                for task, result in zip(still_pending, results):
                    if isinstance(result, asyncio.CancelledError):
                        errors.append((tasks[task], result))
                    elif isinstance(result, BaseException):
                        errors.append((tasks[task], result))

            if not errors:
                errors.append((None, RuntimeError("Movement did not complete")))

            await self._handle_failed_move(pending, previous_positions, errors)
            return

        # Only commit the targets after every motor moved successfully.
        for dof, target in pending.items():
            self._targets[dof] = target
            self._staged_targets.pop(dof, None)

    async def _emergency_stop(self):
        """Trigger emergency stop on every distinct underlying motor."""
        await asyncio.gather(*(motor.emergency_stop() for motor in self._unique_motors()))
