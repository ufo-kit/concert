"""Controller behavior needs no QApplication or Qt dependency."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from concert.base import Parameterizable, Quantity, Parameter, State
from concert.gui.controller import ParameterController, UNREAD
from concert.quantities import q
from concert.tests import TestCase


class TestController(TestCase):
    async def test_cancelled_quantity_reads_preserve_last_observation(self):
        from concert.session.utils import abort_awaiting

        started = asyncio.Event()

        class Device(Parameterizable):
            position = Quantity(q.mm)

            async def _get_position(self):
                if self.block:
                    started.set()
                    await asyncio.Event().wait()
                return self.result

        device = await Device()
        device.block = False
        device.result = 2 * q.mm
        controller = ParameterController(device['position'])
        await controller.read()
        timestamp = controller.last_read_at
        events = []
        controller.subscribe(lambda event, controller: events.append(event))

        for cancel in (controller.cancel_read, abort_awaiting):
            started.clear()
            events.clear()
            device.block = True
            task = controller.request('read')
            await started.wait()
            cancel()
            await asyncio.gather(task, return_exceptions=True)
            assert task.cancelled()
            assert controller.value == 2 * q.mm
            assert controller.last_read_at == timestamp
            assert 'cancelled' in events
            assert 'value' not in events and 'metadata' not in events

        # An actual None result is still a successful quantity read.
        device.block = False
        device.result = None
        await controller.read()
        assert controller.value is None
        assert 'value' in events and 'metadata' in events
        await controller.shutdown()

    async def test_reads_without_task_cancelling_api(self):
        from concert.session.utils import abort_awaiting

        class Python310Task(asyncio.Task):
            def cancelling(self):
                raise AttributeError('Python 3.10 has no Task.cancelling')

        started = asyncio.Event()

        class Device(Parameterizable):
            value = Parameter()

            async def _get_value(self):
                if self.block:
                    started.set()
                    await asyncio.Event().wait()
                return self.result

        device = await Device()
        device.block = False
        device.result = 7
        controller = ParameterController(device['value'])
        loop = asyncio.get_running_loop()
        previous = loop.get_task_factory()
        loop.set_task_factory(lambda loop, coro, **kwargs: Python310Task(coro, loop=loop, **kwargs))
        try:
            await controller.read()
            assert controller.value == 7
            device.result = None
            await controller.read()
            assert controller.value is None
            timestamp = controller.last_read_at
            device.block = True
            task = controller.request('read')
            await started.wait()
            abort_awaiting()
            await asyncio.gather(task, return_exceptions=True)
            assert task.cancelled()
            assert controller.value is None and controller.last_read_at == timestamp
            await controller.shutdown()
        finally:
            loop.set_task_factory(previous)

    async def test_cancelled_shutdown_keeps_write_owned(self):
        param = self.make_param()
        started, release = asyncio.Event(), asyncio.Event()

        async def setter(value):
            started.set()
            await release.wait()
        param.set.side_effect = setter
        controller = ParameterController(param)
        controller.request('write', 3)
        await started.wait()
        shutdown = asyncio.create_task(controller.shutdown())
        await asyncio.sleep(0)
        shutdown.cancel()
        await asyncio.gather(shutdown, return_exceptions=True)
        assert controller.busy
        release.set()
        await controller.shutdown()
        assert controller.written_value == 3

    async def test_concert_abort_does_not_publish_none(self):
        from concert.session.utils import abort_awaiting
        started = asyncio.Event()

        class Device(Parameterizable):
            value = Parameter()

            async def _get_value(self):
                started.set()
                await asyncio.Event().wait()
        device = await Device()
        controller = ParameterController(device['value'])
        task = controller.request('read')
        await started.wait()
        abort_awaiting()
        await asyncio.gather(task, return_exceptions=True)
        assert controller.value is UNREAD and controller.last_read_at is None

    async def test_observer_failures_do_not_change_device_outcome(self):
        controller = ParameterController(self.make_param())

        def broken(event, controller):
            raise RuntimeError('observer failure')
        controller.subscribe(broken)
        await controller.read()
        assert controller.value == 1 and controller.error is None
        await controller.write(2)
        assert controller.written_value == 2 and controller.error is None

    async def test_value_is_published_before_metadata_and_timeout_is_separate(self):
        param = self.make_param()
        param.target_readable = True
        started = asyncio.Event()

        async def target():
            started.set()
            await asyncio.Event().wait()
        param.get_target = target
        controller = ParameterController(param, metadata_timeout=0.01)
        events = []
        controller.subscribe(lambda event, controller: events.append(event))
        task = controller.request('read')
        await started.wait()
        assert controller.value == 1 and 'value' in events
        await task
        assert isinstance(controller.metadata_error, TimeoutError)
        assert controller.error is None

    async def test_cross_loop_use_is_rejected_even_after_operation_finishes(self):
        controller = ParameterController(self.make_param())
        await controller.read()

        def other_loop():
            async def read():
                try:
                    await controller.read()
                except RuntimeError as error:
                    assert 'different asyncio' in str(error)
                else:
                    raise AssertionError('Cross-loop use accepted')
            asyncio.run(read())
        await asyncio.to_thread(other_loop)

    async def test_read_timeout_cleans_cancelled_legacy_getter(self):
        started = asyncio.Event()

        class Device(Parameterizable):
            value = Parameter()

            async def _get_value(self):
                started.set()
                await asyncio.Event().wait()
        device = await Device()
        controller = ParameterController(device['value'], read_timeout=0.01)
        await controller.read()
        assert isinstance(controller.error, TimeoutError)
        assert controller.value is UNREAD and controller.last_read_at is None
        assert not controller.busy

    async def test_metadata_reads_each_source_bound_only_once(self):
        class Device(Parameterizable):
            position = Quantity(q.mm, lower=0 * q.mm, upper=10 * q.mm)

            async def _get_position(self):
                return 1 * q.mm
        device = await Device()
        param = device['position']
        readers = {}
        for name in ('lower_user', 'upper_user', 'lower_external', 'upper_external'):
            original = getattr(param, 'get_' + name)

            async def read(original=original):
                return await original()
            reader = AsyncMock(side_effect=read)
            setattr(param, 'get_' + name, reader)
            readers[name] = reader
        controller = ParameterController(param)
        await controller.read()
        assert controller.lower == 0 * q.mm and controller.upper == 10 * q.mm
        for reader in readers.values():
            reader.assert_awaited_once()

    async def test_public_metadata_and_software_state(self):
        class Device(Parameterizable):
            state = State(default='standby')
            command = Parameter(help='Write command')

            async def _set_command(self, value):
                pass

        device = await Device()
        assert device['state'].readable
        assert await device['state'].get() == 'standby'
        assert not device['command'].readable
        assert device['command'].writable
        assert device['command'].help == 'Write command'

    def make_param(self):
        return SimpleNamespace(get=AsyncMock(return_value=1), set=AsyncMock(),
                               writable=True, locked=False, target_readable=False)

    async def test_request_claims_operation_before_execution(self):
        param = self.make_param()
        controller = ParameterController(param)
        assert controller.value is UNREAD
        task = controller.request('read')
        assert controller.busy
        assert controller.request('write', 2) is None
        await controller.read()
        await task
        param.get.assert_awaited_once()
        param.set.assert_not_awaited()
        assert controller.value == 1

    async def test_shutdown_does_not_cancel_write(self):
        param = self.make_param()
        started, release = asyncio.Event(), asyncio.Event()

        async def setter(value):
            started.set()
            await release.wait()

        param.set.side_effect = setter
        controller = ParameterController(param)
        caller = asyncio.create_task(controller.write(7))
        await started.wait()
        caller.cancel()
        await asyncio.gather(caller, return_exceptions=True)
        assert controller.busy
        shutdown = asyncio.create_task(controller.shutdown())
        await asyncio.sleep(0)
        assert not shutdown.done()
        release.set()
        await shutdown
        assert not controller.busy

    async def test_read_failure_and_recovery(self):
        param = self.make_param()
        controller = ParameterController(param)
        await controller.read()
        param.get.side_effect = RuntimeError('disconnected')
        await controller.read()
        assert str(controller.error) == 'disconnected'
        assert controller.value == 1
        param.get.side_effect = None
        param.get.return_value = None
        await controller.read()
        assert controller.value is None and controller.error is None

    async def test_close_cancels_read(self):
        param = self.make_param()
        release = asyncio.Event()
        param.get.side_effect = lambda: None

        async def getter():
            await release.wait()

        param.get.side_effect = getter
        controller = ParameterController(param)
        controller.request('read')
        await asyncio.sleep(0)
        await controller.shutdown()
        assert controller.closed and not controller.busy
        assert controller.value is UNREAD

    async def test_limits_and_targets(self):
        class Device(Parameterizable):
            position = Quantity(q.mm, lower=0 * q.mm, upper=10 * q.mm)

            async def __ainit__(self):
                await super().__ainit__()
                self.writes = []

            async def _get_position(self):
                return 2 * q.mm

            async def _get_target_position(self):
                return 3 * q.mm

            async def _set_position(self, value):
                self.writes.append(value)

        device = await Device()
        controller = ParameterController(device['position'])
        await controller.read()
        assert controller.target == 3 * q.mm
        await controller.write(20 * q.mm)
        assert controller.error is not None and device.writes == []
        device['position'].lock()
        await controller.write(4 * q.mm)
        assert 'locked' in str(controller.error)
        device['position'].unlock()
        await controller.write(4 * q.mm)
        assert device.writes == [4 * q.mm]

    async def test_limit_update_survives_close(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def upper_setter(value):
            started.set()
            await release.wait()

        class Device(Parameterizable):
            position = Quantity(q.mm, lower=0 * q.mm, upper=10 * q.mm,
                                user_upper_setter=upper_setter)

        device = await Device()
        controller = ParameterController(device['position'])
        controller.request('limits', ('upper', 8 * q.mm))
        await started.wait()
        shutdown = asyncio.create_task(controller.shutdown())
        await asyncio.sleep(0)
        assert not shutdown.done()
        release.set()
        await shutdown
        assert controller.error is None and controller.updated_limit == 'upper'
