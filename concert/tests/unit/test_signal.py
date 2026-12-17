import asyncio
from collections import deque
import gc
import weakref

from concert.signals import signal
from concert.tests import TestCase


class _Emitter:

    @signal
    def changed(self):
        """Emitted when the value changed."""
        pass


class _Receiver:

    def __init__(self):
        self.values = []

    def on_value(self, value):
        self.values.append(value)


class TestSignalClass(TestCase):

    def test_signals_are_bound_per_instance(self):
        first = _Emitter()
        second = _Emitter()

        self.assertIs(first.changed, first.changed)
        self.assertIsNot(first.changed, second.changed)
        self.assertEqual(_Emitter.changed.__doc__, "Emitted when the value changed.")

    def test_sync_listener_without_running_loop(self):
        emitter = _Emitter()
        received = []
        emitter.changed.connect(received.append)

        emitter.changed.emit(1)

        self.assertEqual(received, [1])

    def test_disconnect_variants(self):
        emitter = _Emitter()
        received = []

        def first(value):
            received.append(('first', value))

        def second(value):
            received.append(('second', value))

        emitter.changed.connect(first)
        emitter.changed.connect(second)
        self.assertEqual(emitter.changed.disconnect(first), 1)
        emitter.changed.emit(1)
        self.assertEqual(received, [('second', 1)])

        emitter.changed.connect(first)
        emitter.changed.emit(2)
        self.assertEqual(received[-2:], [('second', 2), ('first', 2)])

        self.assertEqual(emitter.changed.disconnect(), 2)
        emitter.changed.emit(3)
        self.assertEqual(received[-2:], [('second', 2), ('first', 2)])

    def test_disconnect_by_receiver(self):
        emitter = _Emitter()
        receiver = _Receiver()
        emitter.changed.connect(receiver, receiver.on_value)

        self.assertEqual(emitter.changed.disconnect(receiver), 1)
        emitter.changed.emit(1)
        self.assertEqual(receiver.values, [])

    def test_weak_receiver_is_disconnected_automatically(self):
        emitter = _Emitter()
        receiver = _Receiver()
        receiver_ref = weakref.ref(receiver)
        emitter.changed.connect(receiver, receiver.on_value)
        emitter.changed.emit(1)
        self.assertEqual(receiver.values, [1])

        del receiver
        gc.collect()

        self.assertIsNone(receiver_ref())
        emitter.changed.emit(2)

    def test_weak_explicit_receiver_with_plain_listener(self):
        emitter = _Emitter()
        receiver = _Receiver()
        receiver_ref = weakref.ref(receiver)
        received = []

        def listener(value):
            received.append(value)

        emitter.changed.connect(receiver, listener)
        emitter.changed.emit(1)
        self.assertEqual(received, [1])

        del receiver
        gc.collect()

        self.assertIsNone(receiver_ref())
        emitter.changed.emit(2)
        self.assertEqual(received, [1])

    def test_weak_builtin_bound_listener_is_disconnected_automatically(self):
        emitter = _Emitter()
        receiver = deque()
        receiver_ref = weakref.ref(receiver)
        emitter.changed.connect(receiver.append)
        emitter.changed.emit(1)
        self.assertEqual(list(receiver), [1])

        del receiver
        gc.collect()

        self.assertIsNone(receiver_ref())
        emitter.changed.emit(2)

    def test_disconnect_weak_builtin_bound_listener(self):
        emitter = _Emitter()
        receiver = deque()
        emitter.changed.connect(receiver.append)
        self.assertEqual(emitter.changed.disconnect(receiver.append), 1)
        emitter.changed.emit(1)
        self.assertEqual(list(receiver), [])

    def test_disconnect_explicit_receiver_with_other_bound_listener(self):
        emitter = _Emitter()
        receiver = _Receiver()
        listener_owner = _Receiver()
        emitter.changed.connect(receiver, listener_owner.on_value)
        emitter.changed.emit(1)
        self.assertEqual(listener_owner.values, [1])

        self.assertEqual(
            emitter.changed.disconnect(receiver, listener_owner.on_value), 1)
        emitter.changed.emit(2)
        self.assertEqual(listener_owner.values, [1])

    def test_strong_receiver_connection(self):
        emitter = _Emitter()
        receiver = _Receiver()
        receiver_ref = weakref.ref(receiver)
        emitter.changed.connect(receiver, receiver.on_value, weak=False)

        del receiver
        gc.collect()

        self.assertIsNotNone(receiver_ref())
        emitter.changed.emit(1)
        self.assertEqual(receiver_ref().values, [1])

        emitter.changed.disconnect()
        gc.collect()
        self.assertIsNone(receiver_ref())

    async def test_async_listener_is_scheduled(self):
        emitter = _Emitter()
        received = []
        done = asyncio.Event()

        async def listener(value):
            received.append(value)
            done.set()

        emitter.changed.connect(listener)
        emitter.changed.emit(5)
        self.assertEqual(received, [])
        await asyncio.wait_for(done.wait(), timeout=1)
        self.assertEqual(received, [5])

    async def test_awaitable_result_is_scheduled(self):
        emitter = _Emitter()
        received = []
        done = asyncio.Event()

        def listener(value):
            async def run():
                received.append(value)
                done.set()
            return run()

        emitter.changed.connect(listener)
        emitter.changed.emit(5)
        await asyncio.wait_for(done.wait(), timeout=1)
        self.assertEqual(received, [5])

    def test_failing_listener_does_not_block_others(self):
        emitter = _Emitter()
        received = []

        def failing(value):
            raise RuntimeError("not a problem for other listeners")

        def working(value):
            received.append(value)

        emitter.changed.connect(failing)
        emitter.changed.connect(working)
        emitter.changed.emit(1)
        self.assertEqual(received, [1])
