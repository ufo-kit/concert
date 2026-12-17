import asyncio

import numpy as np

from concert.base import LockError, Quantity, SoftLimitError, UnitError
from concert.quantities import q
from concert.tests import TestCase, assert_almost_equal
from concert.devices.motors.base import (
    LinearMotor as BaseLinearMotor,
    RotationMotor as BaseRotationMotor,
)
from concert.devices.motors.dummy import LinearMotor, RotationMotor
from concert.devices.positioners.base import (
    MovementError,
    Positioner as BasePositioner,
    PositionerError,
)
from concert.devices.positioners.dummy import Positioner, ImagingPositioner
from concert.devices.positioners.motor import MotorDof, MotorPositioner


ORIGIN = {
    'x': 0.0 * q.mm,
    'y': 0.0 * q.mm,
    'z': 0.0 * q.mm,
    'rx': 0.0 * q.deg,
    'ry': 0.0 * q.deg,
    'rz': 0.0 * q.deg,
}


class DeclaredPositioner(BasePositioner):
    """Positioner that declares its DOFs as class-level quantities."""

    x = Quantity(q.mm)
    y = Quantity(q.mm, lower=-3 * q.mm, upper=3 * q.mm)
    z = Quantity(q.mm)
    rx = Quantity(q.deg)
    ry = Quantity(q.deg)
    rz = Quantity(q.deg)

    async def __ainit__(self, **kwargs):
        await super().__ainit__(**kwargs)
        self._positions = {
            name: 0 * spec.unit for name, spec in self._dof_specs.items()
        }
        self._targets = dict(self._positions)

    async def _get_dof_position(self, dof):
        return self._positions[dof]

    async def _get_dof_target(self, dof):
        return self._targets[dof]

    async def _write_target(self, dof, value):
        self._targets[dof] = value

    async def _move_to_target(self):
        self._positions = dict(self._targets)


class TestPositionerBase(TestCase):

    async def asyncSetUp(self):
        await super(TestPositionerBase, self).asyncSetUp()
        self.positioner = await Positioner()
        await self.positioner.move_absolute(**ORIGIN)

    async def test_abstract(self):
        with self.assertRaises(TypeError):
            await BasePositioner()

    async def test_default_dofs(self):
        assert self.positioner.dof_names == ('x', 'y', 'z', 'rx', 'ry', 'rz')
        position = await self.positioner.get_position_as_dict()
        assert position == ORIGIN
        assert await self.positioner.get_target_as_dict() == ORIGIN

    async def test_arbitrary_dofs(self):
        positioner = await Positioner(dofs={'u': q.mm, 'theta': q.deg})
        assert positioner.dof_names == ('u', 'theta')
        await positioner.move_absolute(u=2 * q.mm, theta=90 * q.deg)
        position = await positioner.get_position_as_dict()
        assert_almost_equal(position['u'], 2 * q.mm)
        assert_almost_equal(position['theta'], 90 * q.deg)
        assert await positioner.get_target_as_dict() == position

    async def test_dof_spec_variants(self):
        positioner = await Positioner(dofs=[
            ('u', 'millimeter'),
            ('theta', {'units': 'deg'}),
        ])
        assert positioner.get_dof_unit('u') == q.mm
        assert positioner.get_dof_unit('theta') == q.deg
        await positioner.move_absolute(u=2 * q.mm, theta=90 * q.deg)
        assert_almost_equal(await positioner.get_u(), 2 * q.mm)

        with self.assertRaises(PositionerError):
            await Positioner(dofs=[('a', q.mm, 'invalid')])
        with self.assertRaises(PositionerError):
            await Positioner(dofs={'a': {'lower': -1 * q.mm}})
        with self.assertRaises(PositionerError):
            await Positioner(dofs={'a': None})

    async def test_dummy_initial_positions(self):
        positioner = await Positioner(positions={'x': 2 * q.mm})
        assert_almost_equal(await positioner.get_x(), 2 * q.mm)
        assert_almost_equal(await positioner.get_target_x(), 2 * q.mm)

    async def test_move_absolute(self):
        position = {
            'x': 1.0 * q.mm,
            'y': 2.0 * q.mm,
            'z': 3.0 * q.mm,
            'rx': 10.0 * q.deg,
            'ry': 20.0 * q.deg,
            'rz': 30.0 * q.deg,
        }
        await self.positioner.move_absolute(**position)
        measured = await self.positioner.get_position_as_dict()
        for dof, value in position.items():
            assert_almost_equal(measured[dof], value)
        assert await self.positioner.get_target_as_dict() == measured

    async def test_move_absolute_partial(self):
        await self.positioner.move_absolute(x=1 * q.mm, rz=5 * q.deg)
        position = await self.positioner.get_position_as_dict()
        assert_almost_equal(position['x'], 1 * q.mm)
        assert_almost_equal(position['y'], 0 * q.mm)
        assert_almost_equal(position['rz'], 5 * q.deg)

    async def test_units_are_converted(self):
        await self.positioner.move_absolute(x=1 * q.m, rx=np.pi * q.rad)
        position = await self.positioner.get_position_as_dict()
        assert_almost_equal(position['x'], 1000 * q.mm)
        assert_almost_equal(position['rx'], 180 * q.deg)

    async def test_move_relative(self):
        await self.positioner.move_absolute(x=1 * q.mm, rz=5 * q.deg)
        await self.positioner.move_relative(x=2 * q.mm, y=3 * q.mm, rz=-2 * q.deg)
        position = await self.positioner.get_position_as_dict()
        assert_almost_equal(position['x'], 3 * q.mm)
        assert_almost_equal(position['y'], 3 * q.mm)
        assert_almost_equal(position['rz'], 3 * q.deg)
        # Unspecified DOFs remain untouched.
        assert_almost_equal(position['z'], 0 * q.mm)

    async def test_set_get_individual_dof(self):
        await self.positioner.set_x(4 * q.mm)
        await self.positioner.set_rz(45 * q.deg)
        assert_almost_equal(await self.positioner.get_x(), 4 * q.mm)
        assert_almost_equal(await self.positioner.get_rz(), 45 * q.deg)
        assert_almost_equal(await self.positioner.get_target_x(), 4 * q.mm)
        assert_almost_equal(await self.positioner.get_target_rz(), 45 * q.deg)

    async def test_move_to_position_alias(self):
        await self.positioner.move_to_position(y=2 * q.mm)
        assert_almost_equal(await self.positioner.get_y(), 2 * q.mm)

    async def test_unknown_dof(self):
        with self.assertRaises(PositionerError):
            await self.positioner.move_absolute(foo=1 * q.mm)
        with self.assertRaises(PositionerError):
            await self.positioner.move_relative(foo=1 * q.mm)

    async def test_incompatible_unit(self):
        with self.assertRaises(UnitError):
            await self.positioner.move_absolute(x=1 * q.deg)
        with self.assertRaises(UnitError):
            await self.positioner.move_relative(rx=1 * q.mm)

    async def test_limits(self):
        positioner = await Positioner(dofs={
            'a': {'unit': q.mm, 'lower': -1 * q.mm, 'upper': 1 * q.mm}
        })
        await positioner.move_absolute(a=1 * q.mm)
        with self.assertRaises(SoftLimitError):
            await positioner.move_absolute(a=2 * q.mm)
        with self.assertRaises(SoftLimitError):
            await positioner.set_a(2 * q.mm)
        # Invalid relative move is rejected as a whole.
        with self.assertRaises(SoftLimitError):
            await positioner.move_relative(a=1 * q.mm)
        assert_almost_equal(await positioner.get_a(), 1 * q.mm)

    async def test_locked_parameter(self):
        self.positioner['x'].lock()
        try:
            with self.assertRaises(LockError):
                await self.positioner.move_absolute(x=1 * q.mm)
            with self.assertRaises(LockError):
                await self.positioner.move_relative(x=1 * q.mm)
            with self.assertRaises(LockError):
                await self.positioner.set_x(1 * q.mm)
        finally:
            self.positioner['x'].unlock()

    async def test_declared_quantity_dofs(self):
        positioner = await DeclaredPositioner()
        assert positioner.dof_names == ('x', 'y', 'z', 'rx', 'ry', 'rz')
        await positioner.move_absolute(x=1 * q.mm, y=2 * q.mm)
        position = await positioner.get_position_as_dict()
        assert_almost_equal(position['x'], 1 * q.mm)
        assert_almost_equal(position['y'], 2 * q.mm)
        with self.assertRaises(SoftLimitError):
            await positioner.move_absolute(y=4 * q.mm)

    async def test_is_at_target(self):
        assert await self.positioner.get_is_at_target()

    async def test_move_rejected_when_not_at_target(self):
        positioner = await Positioner()

        async def not_at_target():
            return False

        positioner._get_is_at_target = not_at_target
        with self.assertRaises(PositionerError):
            await positioner.move_absolute(x=1 * q.mm)
        assert_almost_equal(await positioner.get_x(), 0 * q.mm)

    async def test_dof_motor_home_and_stop(self):
        async with self.positioner.dof_motor_context('x') as motor:
            await motor.home()
            calls = []

            async def emergency_stop():
                calls.append('emergency')

            async def stop():
                calls.append('stop')

            self.positioner._emergency_stop = emergency_stop
            await motor._stop()
            self.positioner._stop = stop
            await motor._stop()
            assert calls == ['emergency', 'stop']

    async def test_get_dof_motor(self):
        x_motor = await self.positioner.get_dof_motor('x')
        assert isinstance(x_motor, BaseLinearMotor)
        assert await x_motor.get_state() == await self.positioner.get_state()

        await x_motor.set_position(2 * q.mm)
        assert_almost_equal(await self.positioner.get_x(), 2 * q.mm)
        assert_almost_equal(await x_motor.get_position(), 2 * q.mm)
        await self.positioner.release_dof_motor('x')
        with self.assertRaises(RuntimeError):
            await x_motor.set_position(3 * q.mm)

        rx_motor = await self.positioner.get_dof_motor('rx')
        assert isinstance(rx_motor, BaseRotationMotor)
        await rx_motor.set_position(30 * q.deg)
        assert_almost_equal(await self.positioner.get_rx(), 30 * q.deg)
        assert_almost_equal(await rx_motor.get_position(), 30 * q.deg)

        await self.positioner.release_dof_motor('rx')
        with self.assertRaises(RuntimeError):
            await rx_motor.get_position()
        with self.assertRaises(RuntimeError):
            await self.positioner.release_dof_motor('rx')

    async def test_get_dof_motor_locks_other_dofs(self):
        x_motor = await self.positioner.get_dof_motor('x')
        with self.assertRaises(RuntimeError):
            await self.positioner.get_dof_motor('y')
        with self.assertRaises(RuntimeError):
            await self.positioner.move_absolute(y=1 * q.mm)
        with self.assertRaises(RuntimeError):
            await self.positioner.set_y(1 * q.mm)

        await x_motor.set_position(1 * q.mm)
        assert_almost_equal(await self.positioner.get_x(), 1 * q.mm)

        await self.positioner.release_dof_motor('x')
        with self.assertRaises(RuntimeError):
            await x_motor.set_position(2 * q.mm)
        await self.positioner.move_absolute(y=1 * q.mm)
        assert_almost_equal(await self.positioner.get_y(), 1 * q.mm)
        with self.assertRaises(RuntimeError):
            await self.positioner.release_dof_motor()

        x_motor = await self.positioner.get_dof_motor('x')
        with self.assertRaises(RuntimeError):
            await self.positioner.release_dof_motor('y')
        await self.positioner.release_dof_motor('x')
        with self.assertRaises(RuntimeError):
            await x_motor.get_position()

    async def test_dof_motor_context(self):
        async with self.positioner.dof_motor_context('y') as motor:
            assert isinstance(motor, BaseLinearMotor)
            await motor.set_position(3 * q.mm)
            with self.assertRaises(RuntimeError):
                await self.positioner.move_absolute(z=1 * q.mm)
        assert_almost_equal(await self.positioner.get_y(), 3 * q.mm)
        with self.assertRaises(RuntimeError):
            await motor.get_position()
        # Reservation is released after leaving the context.
        await self.positioner.move_absolute(z=1 * q.mm)

    async def test_dof_motor_without_lock(self):
        async with self.positioner.dof_motor_context('x', lock=False) as motor_x:
            async with self.positioner.dof_motor_context('y', lock=False) as motor_y:
                await motor_x.set_position(1 * q.mm)
                await motor_y.set_position(2 * q.mm)
        assert_almost_equal(await self.positioner.get_x(), 1 * q.mm)
        assert_almost_equal(await self.positioner.get_y(), 2 * q.mm)
        with self.assertRaises(RuntimeError):
            await motor_x.get_position()
        with self.assertRaises(RuntimeError):
            await motor_y.get_position()

    async def test_get_dof_motor_invalid_dof(self):
        with self.assertRaises(ValueError):
            await self.positioner.get_dof_motor('foo')
        with self.assertRaises(PositionerError):
            self.positioner.get_dof_unit('foo')

    async def test_get_dof_motor_custom_dofs(self):
        positioner = await Positioner(dofs={'u': q.m, 'theta': q.rad})
        u_motor = await positioner.get_dof_motor('u')
        assert isinstance(u_motor, BaseLinearMotor)
        await u_motor.set_position(2 * q.m)
        assert_almost_equal(await positioner.get_u(), 2 * q.m)
        await positioner.release_dof_motor('u')
        theta_motor = await positioner.get_dof_motor('theta')
        assert isinstance(theta_motor, BaseRotationMotor)
        await positioner.release_dof_motor('theta')

    async def test_get_dof_motor_cancellation_releases_locks(self):
        # Block the reservation while it is waiting for the 'ry' lock so it
        # has already acquired the preceding DOF locks.
        await self.positioner._dof_locks['ry'].acquire()
        try:
            task = asyncio.create_task(self.positioner.get_dof_motor('rz'))
            await asyncio.sleep(0)
            assert not task.done()
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            other_locks = (
                lock for name, lock in self.positioner._dof_locks.items()
                if name != 'ry'
            )
            assert not any(lock.locked() for lock in other_locks)
            assert self.positioner._locked_dof is None
            await self.positioner.move_absolute(x=1 * q.mm)
        finally:
            self.positioner._dof_locks['ry'].release()


class TestImagingPositioner(TestCase):

    async def asyncSetUp(self):
        await super(TestImagingPositioner, self).asyncSetUp()
        self.positioner = await ImagingPositioner()
        await self.positioner.move_absolute(**ORIGIN)
        self._pixel_width_position = (
            await self.positioner.detector.get_pixel_width()
        ).to(q.mm)
        self._pixel_height_position = (
            await self.positioner.detector.get_pixel_height()
        ).to(q.mm)

    async def test_move_absolute_pixels(self):
        await self.positioner.move_absolute(
            x=100.0 * q.pixel, y=200.0 * q.pixel, z=0.0 * q.pixel
        )
        position = await self.positioner.get_position_as_dict()
        assert_almost_equal(position['x'], 100 * self._pixel_width_position)
        assert_almost_equal(position['y'], 200 * self._pixel_height_position)
        assert_almost_equal(position['z'], 0 * q.mm)

        # Cannot set z by pixel size.
        with self.assertRaises(PositionerError):
            await self.positioner.move_absolute(z=3.0 * q.pixel)

    async def test_move_relative_pixels(self):
        await self.positioner.move_relative(x=100 * q.px, y=200 * q.px)
        position = await self.positioner.get_position_as_dict()
        assert_almost_equal(position['x'], 100 * self._pixel_width_position)
        assert_almost_equal(position['y'], 200 * self._pixel_height_position)

        with self.assertRaises(PositionerError):
            await self.positioner.move_relative(z=1 * q.px)


class TestMotorPositioner(TestCase):

    async def asyncSetUp(self):
        await super(TestMotorPositioner, self).asyncSetUp()
        self.motors = {
            'x': await LinearMotor(),
            'y': await LinearMotor(),
            'z': await LinearMotor(),
            'rx': await RotationMotor(),
            'ry': await RotationMotor(),
            'rz': await RotationMotor(),
        }
        self.positioner = await MotorPositioner(motors=self.motors)

    async def test_dofs_and_units(self):
        assert self.positioner.dof_names == ('x', 'y', 'z', 'rx', 'ry', 'rz')
        assert self.positioner.get_dof_unit('x') == q.mm
        assert self.positioner.get_dof_unit('rx') == q.deg
        assert await self.positioner.get_position_as_dict() == ORIGIN

    async def test_move_absolute_and_relative(self):
        await self.positioner.move_absolute(x=1 * q.mm, rz=10 * q.deg)
        assert_almost_equal(await self.motors['x'].get_position(), 1 * q.mm)
        assert_almost_equal(await self.motors['rz'].get_position(), 10 * q.deg)

        await self.positioner.move_relative(x=2 * q.mm, rz=-5 * q.deg)
        position = await self.positioner.get_position_as_dict()
        assert_almost_equal(position['x'], 3 * q.mm)
        assert_almost_equal(position['rz'], 5 * q.deg)
        assert_almost_equal(position['y'], 0 * q.mm)

    async def test_individual_dof(self):
        await self.positioner.set_y(4 * q.mm)
        assert_almost_equal(await self.motors['y'].get_position(), 4 * q.mm)
        assert_almost_equal(await self.positioner.get_target_y(), 4 * q.mm)

    async def test_dof_motor(self):
        async with self.positioner.dof_motor_context('y') as motor:
            assert isinstance(motor, BaseLinearMotor)
            await motor.set_position(2 * q.mm)
            assert_almost_equal(await self.motors['y'].get_position(), 2 * q.mm)
            with self.assertRaises(RuntimeError):
                await self.positioner.move_absolute(x=1 * q.mm)
        assert_almost_equal(await self.positioner.get_y(), 2 * q.mm)
        await self.positioner.move_absolute(x=1 * q.mm)

    async def test_direction(self):
        motor = await LinearMotor()
        positioner = await MotorPositioner(motors={
            'u': MotorDof(motor, direction=-1, lower=-5 * q.mm, upper=5 * q.mm)
        })
        await positioner.move_absolute(u=2 * q.mm)
        assert_almost_equal(await motor.get_position(), -2 * q.mm)
        assert_almost_equal(await positioner.get_u(), 2 * q.mm)
        with self.assertRaises(SoftLimitError):
            await positioner.move_absolute(u=6 * q.mm)

    async def test_tuple_direction_and_explicit_unit(self):
        motor = await LinearMotor()
        positioner = await MotorPositioner(motors={
            'u': (motor, -1),
            'theta': {'motor': await RotationMotor(), 'unit': q.rad},
        })
        assert positioner.get_dof_unit('u') == q.mm
        assert positioner.get_dof_unit('theta') == q.rad
        await positioner.move_absolute(u=1 * q.mm, theta=np.pi / 2 * q.rad)
        assert_almost_equal(await motor.get_position(), -1 * q.mm)
        assert_almost_equal(await positioner.get_theta(), np.pi / 2 * q.rad)

        iterable_positioner = await MotorPositioner(motors=[
            ('u', await LinearMotor()),
        ])
        assert iterable_positioner.dof_names == ('u',)

    async def test_invalid_motor(self):
        with self.assertRaises(TypeError):
            MotorDof(object())
        with self.assertRaises(PositionerError):
            await MotorPositioner(motors={'x': object()})
        with self.assertRaises(PositionerError):
            await MotorPositioner(motors={'x': {'unit': q.mm}})
        with self.assertRaises(PositionerError):
            await MotorPositioner(motors={'x': {
                'motor': await LinearMotor(),
                'unknown_option': 1,
            }})
        with self.assertRaises(PositionerError):
            await MotorPositioner(motors={})

    async def test_motor_limits_checked_before_moving(self):
        positioner = await MotorPositioner(motors={
            'x': self.motors['x'],
            'y': self.motors['y'],
        })
        await self.motors['x']['position'].set_lower(-2 * q.mm)
        await self.motors['x']['position'].set_upper(2 * q.mm)

        with self.assertRaises(SoftLimitError):
            await positioner.move_absolute(x=3 * q.mm, y=1 * q.mm)

        # Validation happens before any motor starts moving.
        assert_almost_equal(await self.motors['x'].get_position(), 0 * q.mm)
        assert_almost_equal(await self.motors['y'].get_position(), 0 * q.mm)
        assert_almost_equal(await positioner.get_x(), 0 * q.mm)
        assert_almost_equal(await positioner.get_target_x(), 0 * q.mm)

    async def test_motor_limits_with_direction(self):
        motor = await LinearMotor()
        await motor['position'].set_lower(-2 * q.mm)
        await motor['position'].set_upper(2 * q.mm)
        positioner = await MotorPositioner(motors={
            'u': MotorDof(motor, direction=-1),
        })
        with self.assertRaises(SoftLimitError):
            await positioner.move_absolute(u=3 * q.mm)
        assert_almost_equal(await motor.get_position(), 0 * q.mm)

    async def test_combined_state(self):
        assert await self.positioner.get_state() == 'standby'

        motor = await LinearMotor(upper_hard_limit=2 * q.mm)
        motor._position = 3 * q.mm
        positioner = await MotorPositioner(motors={
            'a': motor,
            'b': await LinearMotor(),
        })
        assert await positioner.get_state() == 'hard-limit'

    async def test_combined_state_unknown_on_error(self):
        async def broken_state():
            raise RuntimeError('no state')

        self.motors['x'].get_state = broken_state
        assert await self.positioner.get_state() == 'unknown'

    async def test_combined_state_custom_state(self):
        async def standby():
            return 'standby'

        async def custom():
            return 'warmup'

        self.motors['x'].get_state = standby
        self.motors['y'].get_state = custom
        assert await self.positioner.get_state() == 'warmup'

    async def test_rollback_on_failure(self):
        positioner = await MotorPositioner(motors={
            'x': self.motors['x'],
            'y': self.motors['y'],
        })
        await positioner.move_absolute(x=1 * q.mm, y=1 * q.mm)

        motor = self.motors['y']
        original_set_position = motor.set_position
        calls = 0

        async def flaky_set_position(position):
            nonlocal calls
            calls += 1
            if calls == 1:
                await asyncio.sleep(0.002)
                raise RuntimeError('motor failed')
            return await original_set_position(position)

        motor.set_position = flaky_set_position

        with self.assertRaises(MovementError) as context:
            await positioner.move_absolute(x=5 * q.mm, y=5 * q.mm)

        assert 'motor failed' in str(context.exception)
        position = await positioner.get_position_as_dict()
        assert_almost_equal(position['x'], 1 * q.mm)
        assert_almost_equal(position['y'], 1 * q.mm)
        assert await positioner.get_target_as_dict() == position

    async def test_stop_on_failure(self):
        motor_x = await LinearMotor()
        motor_y = await LinearMotor()
        positioner = await MotorPositioner(
            motors={'x': motor_x, 'y': motor_y},
            on_failure='stop',
        )

        async def failing_set_position(position):
            await asyncio.sleep(0.05)
            raise RuntimeError('motor failed')

        motor_y.set_position = failing_set_position

        with self.assertRaises(MovementError):
            await positioner.move_absolute(x=5 * q.mm, y=5 * q.mm)

        # x completed before the failure and is not rolled back.
        assert_almost_equal(await motor_x.get_position(), 5 * q.mm)
        assert_almost_equal(await positioner.get_x(), 5 * q.mm)
        assert_almost_equal(await positioner.get_target_x(), 5 * q.mm)

    async def test_invalid_on_failure(self):
        with self.assertRaises(ValueError):
            await MotorPositioner(
                motors={'x': await LinearMotor()},
                on_failure='explode',
            )

    async def test_rollback_failure_is_reported(self):
        motor_x = await LinearMotor()
        motor_y = await LinearMotor()
        positioner = await MotorPositioner(motors={'x': motor_x, 'y': motor_y})
        await positioner.move_absolute(x=1 * q.mm, y=1 * q.mm)

        calls = 0

        async def failing_set_position(position):
            nonlocal calls
            calls += 1
            if calls == 1:
                await asyncio.sleep(0.002)
                raise RuntimeError('move failed')
            raise RuntimeError('rollback failed')

        motor_y.set_position = failing_set_position

        with self.assertRaises(MovementError) as context:
            await positioner.move_absolute(x=5 * q.mm, y=5 * q.mm)

        assert 'move failed' in str(context.exception)
        assert 'rollback failed' in str(context.exception)
        assert context.exception.rollback_errors
        position = await positioner.get_position_as_dict()
        assert_almost_equal(position['x'], 1 * q.mm)
        assert_almost_equal(position['y'], 1 * q.mm)
        assert await positioner.get_target_as_dict() == position

    async def test_failure_stops_still_moving_motor(self):
        motor_x = await LinearMotor()
        await motor_x.set_motion_velocity(1 * q.mm / q.s)
        motor_y = await LinearMotor()
        positioner = await MotorPositioner(
            motors={'x': motor_x, 'y': motor_y},
            on_failure='stop',
        )

        async def failing_set_position(position):
            await asyncio.sleep(0.02)
            raise RuntimeError('motor failed')

        motor_y.set_position = failing_set_position

        with self.assertRaises(MovementError):
            await positioner.move_absolute(x=10 * q.mm, y=10 * q.mm)

        assert await motor_x.get_state() == 'standby'
        position_x = await motor_x.get_position()
        assert 0 * q.mm < position_x < 1 * q.mm
        assert_almost_equal(await positioner.get_target_x(), position_x)

    async def test_cancellation_stops_motors_and_syncs_targets(self):
        motor_x = await LinearMotor()
        await motor_x.set_motion_velocity(1 * q.mm / q.s)
        motor_y = await LinearMotor()
        await motor_y.set_motion_velocity(1 * q.mm / q.s)
        positioner = await MotorPositioner(motors={'x': motor_x, 'y': motor_y})

        task = positioner.move_absolute(x=10 * q.mm, y=10 * q.mm)
        for _ in range(100):
            if (await motor_x.get_state() == 'moving'
                    and await motor_y.get_state() == 'moving'):
                break
            await asyncio.sleep(0.001)
        else:
            self.fail("Motors did not start moving")

        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        assert await motor_x.get_state() == 'standby'
        assert await motor_y.get_state() == 'standby'
        position = await positioner.get_position_as_dict()
        target = await positioner.get_target_as_dict()
        assert target == position
        assert 0 * q.mm < position['x'] < 1 * q.mm
        assert not positioner._staged_targets
        assert not positioner._pending_dofs

    async def test_stop_motor_errors_are_collected(self):
        motor_x = await LinearMotor()
        motor_y = await LinearMotor()
        positioner = await MotorPositioner(motors={'x': motor_x, 'y': motor_y})

        async def broken_state():
            raise RuntimeError('state failed')

        async def moving():
            return 'moving'

        async def failing_stop():
            raise RuntimeError('stop failed')

        motor_x.get_state = broken_state
        motor_y.get_state = moving
        motor_y.stop = failing_stop

        errors = await positioner._stop_motors()
        assert len(errors) == 2
        assert 'state failed' in str(errors[0])
        assert 'stop failed' in str(errors[1])

    async def test_emergency_stop(self):
        calls = []
        for name, motor in self.motors.items():
            async def stop(name=name):
                calls.append(name)
            motor.emergency_stop = stop

        await self.positioner.emergency_stop()
        assert sorted(calls) == sorted(self.motors)
