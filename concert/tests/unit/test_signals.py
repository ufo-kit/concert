import asyncio

from concert.base import (LockError, Parameter, Parameterizable, Quantity,
                          SoftLimitError, UnitError, WriteAccessError)
from concert.devices.motors.dummy import LinearMotor
from concert.quantities import q
from concert.tests import TestCase


def _record_into(target):
    def record(value):
        target.append(value)
    return record


class _ParameterDevice(Parameterizable):

    value = Parameter()
    read_only = Parameter()

    async def __ainit__(self):
        self._value = 0
        await super().__ainit__()

    async def _get_value(self):
        return self._value

    async def _set_value(self, value):
        self._value = value


class _QuantityDevice(Parameterizable):

    value = Quantity(q.mm)

    async def __ainit__(self, value=None):
        self._value = 0 * q.mm if value is None else value
        await super().__ainit__()

    async def _get_value(self):
        return self._value

    async def _set_value(self, value):
        self._value = value


class _UserLimitDevice(_QuantityDevice):

    async def __ainit__(self):
        await super().__ainit__()
        self.user_lower = None
        self.user_upper = None
        param = self['value']
        param._user_lower_getter = self._get_user_lower
        param._user_lower_setter = self._set_user_lower
        param._user_upper_getter = self._get_user_upper
        param._user_upper_setter = self._set_user_upper

    async def _get_user_lower(self):
        return self.user_lower

    async def _set_user_lower(self, value):
        self.user_lower = value

    async def _get_user_upper(self):
        return self.user_upper

    async def _set_user_upper(self, value):
        self.user_upper = value


class TestValueSetSignal(TestCase):

    async def test_parameter_value_set(self):
        device = await _ParameterDevice()
        received = []
        device['value'].value_set.connect(_record_into(received))

        await device.set_value(42)

        self.assertEqual(received, [42])
        self.assertEqual(await device.get_value(), 42)

    async def test_quantity_value_set_converts_to_parameter_unit(self):
        device = await _QuantityDevice()
        received = []
        device['value'].value_set.connect(_record_into(received))

        await device.set_value(2000 * q.um)

        self.assertEqual(received, [2 * q.mm])

    async def test_value_set_not_emitted_on_error(self):
        device = await _ParameterDevice()
        received = []
        device['value'].value_set.connect(_record_into(received))
        device['read_only'].value_set.connect(_record_into(received))

        device['value'].lock()
        with self.assertRaises(LockError):
            await device.set_value(1)
        device['value'].unlock()

        with self.assertRaises(WriteAccessError):
            await device['read_only'].set(1)

        self.assertEqual(received, [])

    async def test_value_set_not_emitted_on_failed_quantity_set(self):
        device = await _QuantityDevice()
        received = []
        device['value'].value_set.connect(_record_into(received))
        await device['value'].set_lower(-1 * q.mm)
        await device['value'].set_upper(1 * q.mm)

        with self.assertRaises(SoftLimitError):
            await device.set_value(2 * q.mm)
        with self.assertRaises(UnitError):
            await device.set_value(1 * q.s)

        self.assertEqual(received, [])

    async def test_connect_and_disconnect_async_slot(self):
        motor1 = await LinearMotor()
        motor2 = await LinearMotor()
        received = []
        handled = asyncio.Event()

        async def sync_position(value):
            received.append(value)
            await motor2.set_position(value)
            handled.set()

        signal = motor1['position'].value_set
        signal.connect(sync_position)
        await motor1.set_position(25 * q.mm)
        await asyncio.wait_for(handled.wait(), timeout=1)

        self.assertEqual(received, [25 * q.mm])
        self.assertEqual(await motor2.get_position(), 25 * q.mm)

        self.assertEqual(signal.disconnect(listener=sync_position), 1)
        handled.clear()
        await motor1.set_position(10 * q.mm)
        await motor2.set_position(20 * q.mm)
        await asyncio.sleep(0.05)

        self.assertFalse(handled.is_set())
        self.assertEqual(await motor2.get_position(), 20 * q.mm)

    async def test_connect_bound_receiver_method(self):
        motor1 = await LinearMotor()
        motor2 = await LinearMotor()
        signal = motor1['position'].value_set
        signal.connect(motor2, motor2.set_position)

        await motor1.set_position(25 * q.mm)
        for _ in range(100):
            if await motor2.get_position() == 25 * q.mm:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(await motor2.get_position(), 25 * q.mm)

        self.assertEqual(signal.disconnect(motor2, motor2.set_position), 1)
        await motor1.set_position(10 * q.mm)
        await motor2.set_position(20 * q.mm)
        await asyncio.sleep(0.05)
        self.assertEqual(await motor2.get_position(), 20 * q.mm)


class TestLimitSignals(TestCase):

    async def test_limit_change_signals(self):
        device = await _QuantityDevice()
        lower = []
        upper = []
        device['value'].lower_limit_changed.connect(_record_into(lower))
        device['value'].upper_limit_changed.connect(_record_into(upper))

        await device['value'].set_lower(-5 * q.mm)
        await device['value'].set_lower(-1 * q.mm)
        await device['value'].set_upper(5 * q.mm)
        await device['value'].set_upper(None)

        self.assertEqual(lower, [-5 * q.mm, -1 * q.mm])
        self.assertEqual(upper, [5 * q.mm, None])

        # Failed changes must not emit a signal
        await device['value'].set_upper(10 * q.mm)
        lower_count = len(lower)
        upper_count = len(upper)
        with self.assertRaises(ValueError):
            await device['value'].set_lower(10 * q.mm)
        with self.assertRaises(ValueError):
            await device['value'].set_upper(-1 * q.mm)
        with self.assertRaises(UnitError):
            await device['value'].set_lower(-1 * q.s)
        self.assertEqual(len(lower), lower_count)
        self.assertEqual(len(upper), upper_count)

    async def test_limit_change_signals_with_user_defined_setters(self):
        device = await _UserLimitDevice()
        lower = []
        upper = []
        device['value'].lower_limit_changed.connect(_record_into(lower))
        device['value'].upper_limit_changed.connect(_record_into(upper))

        await device['value'].set_lower(-2 * q.mm)
        await device['value'].set_upper(2 * q.mm)

        self.assertEqual(lower, [-2 * q.mm])
        self.assertEqual(upper, [2 * q.mm])
        self.assertEqual(device.user_lower, -2 * q.mm)
        self.assertEqual(device.user_upper, 2 * q.mm)

    async def test_locked_limits_do_not_emit_change_signals(self):
        device = await _QuantityDevice()
        lower = []
        device['value'].lower_limit_changed.connect(_record_into(lower))
        device['value'].lock_limits()

        with self.assertRaises(LockError):
            await device['value'].set_lower(-1 * q.mm)
        with self.assertRaises(LockError):
            await device['value'].set_lower(None)

        self.assertEqual(lower, [])

    async def test_limits_lock_signals(self):
        device = await _QuantityDevice()
        events = []
        device['value'].limits_locked.connect(lambda: events.append('locked'))
        device['value'].limits_unlocked.connect(lambda: events.append('unlocked'))

        device['value'].lock_limits()
        device['value'].lock_limits()
        self.assertEqual(events, ['locked'])

        device['value'].unlock_limits()
        device['value'].unlock_limits()
        self.assertEqual(events, ['locked', 'unlocked'])

        device['value'].lock_limits(permanent=True)
        with self.assertRaises(LockError):
            device['value'].unlock_limits()
        self.assertEqual(events, ['locked', 'unlocked', 'locked'])
