"""
Test experiments. Logging is disabled, so just check the directory and log
files creation.
"""
import asyncio
import inspect
import json
import logging
import os.path as op
import tempfile
import shutil
import unittest
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import concert.config as cfg
from concert.base import Parameter, Parameterizable, Quantity
from concert.quantities import q
from concert.coroutines.base import start
from concert.coroutines.sinks import Accumulate, null
from concert.experiments.base import (Acquisition, Consumer as AcquisitionConsumer, Experiment,
                                      ExperimentError, local)
from concert.experiments.imaging import (tomo_angular_step, tomo_max_speed,
                                         tomo_projections_number, frames)
from concert.experiments.addons import base as addon_base
from concert.experiments.addons import local as local_addon
from concert.experiments.addons import tango as tango_addon
from concert.experiments.addons.base import Addon
from concert.experiments.addons.local import (Accumulator as LocalAccumulator,
                                              Consumer as LocalConsumer,
                                              ImageWriter as LocalImageWriter)
from concert.devices.cameras.dummy import Camera
from concert.devices.shutters.dummy import Shutter
from concert.devices.motors.dummy import LinearMotor
from concert.helpers import CommData
from concert.loghandler import RemoteLoggingHandler
from concert.tests import TestCase, suppressed_logging, assert_almost_equal
from concert.storage import DirectoryWalker, DummyWalker, RemoteDirectoryWalker
from concert.tests.util.mocks import MockWalkerDevice


class BrokenDeviceException(Exception):
    pass


class BrokenDevice(LinearMotor):
    async def _get_position(self):
        raise BrokenDeviceException("Broken device")


class MetadataDevice(Parameterizable):
    value = Parameter()
    position = Quantity(q.mm)

    async def __ainit__(self, **kwargs):
        await super().__ainit__(**kwargs)
        self._value = "ready"
        self._position = 1 * q.mm
        await self["position"].set_lower(-2 * q.mm)
        await self["position"].set_upper(3 * q.mm)

    async def _get_value(self):
        return self._value

    async def _get_position(self):
        return self._position

    async def _get_target_position(self):
        return 2 * q.mm

    async def _get_position_lower_external_limit(self):
        return -5 * q.mm

    async def _get_position_upper_external_limit(self):
        return 5 * q.mm


class VisitChecker(object):

    """Use this to check that a callback was called."""

    def __init__(self):
        self.visited = False

    async def visit(self, *args, **kwargs):
        self.visited = True


class DummyAddon(Addon):

    remote = False

    async def __ainit__(self, **kwargs):
        await super().__ainit__(experiment=None, acquisitions=[], **kwargs)

    def _make_consumers(self, acquisitions):
        return dict((acq, AcquisitionConsumer(local(null))) for acq in acquisitions)

    def is_attached(self, acquisitions):
        for acq in acquisitions:
            for consumer in self._consumers:
                if acq.contains(consumer):
                    return True

        return False


class ExperimentSimple(Experiment):
    async def __ainit__(self, *, walker, **kwargs):
        acq = await Acquisition(name="test", producer_corofunc=self._run_test_acq)
        await super().__ainit__(acquisitions=[acq], walker=walker, **kwargs)

    @local
    async def _run_test_acq(self):
        for i in range(10):
            await asyncio.sleep(0.1)
            yield np.random.random((100, 100))


class ExperimentException(Experiment):
    async def __ainit__(self, *, walker, **kwargs):
        acq = await Acquisition(name="test", producer_corofunc=self._run_test_acq)
        await super().__ainit__(acquisitions=[acq], walker=walker, **kwargs)

    @local
    async def _run_test_acq(self):
        for i in range(2):
            yield i
        raise Exception("Run test acq")


@suppressed_logging
def test_tomo_angular_step():
    truth = np.arctan(2 / 100) * q.rad
    assert_almost_equal(truth, tomo_angular_step(100 * q.px))


@suppressed_logging
def test_projections_number():
    width = 100
    half_rotation = np.pi * q.rad
    angular_step = np.arctan(2 / width) * q.rad
    truth = int(np.ceil((half_rotation / angular_step).magnitude))
    assert truth == tomo_projections_number(width * q.px)


@suppressed_logging
def test_tomo_max_speed():
    width = 100
    frame_rate = 100 / q.s
    truth = np.arctan(2 / width) * q.rad * frame_rate
    assert_almost_equal(truth, tomo_max_speed(width * q.px, frame_rate))


class TestImagingFunctions(TestCase):

    async def test_frames(self):
        acc = Accumulate()
        await acc(frames(5, await Camera()))
        assert len(acc.items) == 5


class TestAcquisition(TestCase):

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.acquired = False
        self.item = None
        self.acquisition = await Acquisition(name='foo', producer_corofunc=self.produce, acquire=self.acquire)
        self.acquisition.add_consumer(AcquisitionConsumer(self.consume))

    async def test_run(self):
        await self.acquisition.run()
        self.assertTrue(self.acquired)
        self.assertEqual(1, self.item)
        self.assertEqual('standby', await self.acquisition.get_state())

    async def test_run_is_the_only_execution_entrypoint(self):
        self.assertFalse(hasattr(self.acquisition, '__call__'))

        with self.assertRaises(TypeError):
            self.acquisition()

    async def acquire(self):
        self.acquired = True

    @local
    async def produce(self):
        yield 1

    @local
    async def consume(self, producer):
        async for item in producer:
            self.item = item


class TestExperimentBase(TestCase):

    async def asyncSetUp(self):
        await super(TestExperimentBase, self).asyncSetUp()
        self.acquired = 0
        self.root = ''
        self.walker = await DummyWalker(root=self.root)
        self.name_fmt = 'run_{:>04}'
        self.visited = 0
        self.foo = await Acquisition(name="foo", producer_corofunc=self.produce, acquire=self.acquire)
        self.foo.add_consumer(AcquisitionConsumer(self.consume))
        self.bar = await Acquisition(name="bar", producer_corofunc=self.produce, acquire=self.acquire)
        self.acquisitions = [self.foo, self.bar]
        self.num_produce = 2
        self.item = None

    async def acquire(self):
        self.acquired += 1

    @local
    async def produce(self):
        self.visited += 1
        for i in range(self.num_produce):
            yield np.ones((1,)) * i

    @local
    async def consume(self, producer):
        async for item in producer:
            self.item = item


class TestExperiment(TestExperimentBase):

    async def asyncSetUp(self):
        await super(TestExperiment, self).asyncSetUp()
        self.experiment = await Experiment(acquisitions=self.acquisitions, walker=self.walker, name_fmt=self.name_fmt)
        self.visit_checker = VisitChecker()

    async def test_run(self):
        await self.experiment.run()
        self.assertEqual(self.visited, len(self.experiment.acquisitions))
        self.assertEqual(self.acquired, len(self.experiment.acquisitions))

        await self.experiment.run()
        self.assertEqual(self.visited, 2 * len(self.experiment.acquisitions))

        truth = set([op.join(self.root, self.name_fmt.format(i)) for i in range(2)])
        self.assertEqual(truth, await self.walker.paths)

        # Consumers must be called
        self.assertTrue(self.item is not None)

    def test_swap(self):
        self.experiment.swap(self.foo, self.bar)
        self.assertEqual(self.experiment.acquisitions[0], self.bar)
        self.assertEqual(self.experiment.acquisitions[1], self.foo)

    def test_get_by_name(self):
        self.assertEqual(self.foo, self.experiment.get_acquisition('foo'))
        self.assertRaises(ExperimentError, self.experiment.get_acquisition, 'non-existing')

    def test_acquisition_access(self):
        with self.assertRaises(AttributeError):
            self.experiment.acquisitions.remove(self.bar)

    def test_add(self):
        self.assertEqual(self.experiment.foo, self.foo)
        self.assertEqual(self.experiment.bar, self.bar)

    async def test_add_rejects_duplicate_acquisitions(self):
        with self.assertRaises(ValueError):
            self.experiment.add(self.foo)

        duplicate = await Acquisition(name="foo", producer_corofunc=self.produce)
        with self.assertRaises(ValueError):
            self.experiment.add(duplicate)

        self.assertEqual(self.experiment.acquisitions, (self.foo, self.bar))

    def test_remove(self):
        self.experiment.remove(self.bar)
        self.assertFalse(hasattr(self.experiment, 'bar'))
        self.assertNotIn(self.bar, self.experiment.acquisitions)

    async def test_prepare(self):
        self.experiment.prepare = self.visit_checker.visit
        await self.experiment.run()
        self.assertTrue(self.visit_checker.visited)

    async def test_finish(self):
        self.experiment.finish = self.visit_checker.visit
        await self.experiment.run()
        self.assertTrue(self.visit_checker.visited)

    async def test_consumer_addon(self):
        accumulate = Accumulate()
        consumer = await LocalConsumer(consumer=accumulate, experiment=self.experiment,
                                       acquisitions=[self.acquisitions[0]])
        await self.experiment.run()
        self.assertEqual(accumulate.items, list(range(self.num_produce)))

    async def test_addon_initializers_run_once(self):
        initializers = (
            ("local consumer", local_addon.Consumer),
            ("consumer", addon_base.Consumer),
            ("addon", addon_base.Addon),
            ("parameterizable", Parameterizable),
        )
        calls = Counter()

        with ExitStack() as stack:
            for name, cls in initializers:
                original = cls.__ainit__

                def make_count_call(name, original):
                    sig = inspect.signature(original)

                    # Create a wrapper with the same signature as the original
                    async def count_call(*args, **kwargs):
                        calls[name] += 1
                        await original(*args, **kwargs)

                    # Set the wrapper's signature to match the original
                    count_call.__signature__ = sig

                    return count_call

                stack.enter_context(patch.object(cls, "__ainit__", make_count_call(name, original)))

            await LocalConsumer(
                consumer=Accumulate(),
                experiment=self.experiment,
                acquisitions=[self.acquisitions[0]]
            )

        self.assertEqual(calls, Counter(name for name, _ in initializers))

    async def test_tango_addon_initializers_run_once(self):
        class TangoDevice:
            def set_timeout_millis(self, value):
                self.timeout = value

            async def write_attribute(self, name, value):
                self.attribute = (name, value)

        initializers = (
            ("tango benchmarker", tango_addon.Benchmarker),
            ("tango mixin", tango_addon.TangoMixin),
            ("benchmarker", addon_base.Benchmarker),
            ("addon", addon_base.Addon),
            ("parameterizable", Parameterizable),
        )
        calls = Counter()
        device = TangoDevice()
        endpoint = CommData("localhost", 1234, "tcp", 0, 0)

        with ExitStack() as stack:
            for name, cls in initializers:
                original = cls.__ainit__

                def make_count_call(name, original):
                    sig = inspect.signature(original)

                    # Create a wrapper with the same signature as the original
                    async def count_call(*args, **kwargs):
                        calls[name] += 1
                        await original(*args, **kwargs)

                    # Set the wrapper's signature to match the original
                    count_call.__signature__ = sig

                    return count_call

                stack.enter_context(patch.object(cls, "__ainit__", make_count_call(name, original)))

            await tango_addon.Benchmarker(
                experiment=self.experiment,
                device=device,
                endpoint=endpoint,
                acquisitions=[]
            )

        self.assertEqual(calls, Counter(name for name, _ in initializers))
        self.assertEqual(device.attribute, ("endpoint", endpoint.client_endpoint))

    async def test_image_writing(self):
        data_dir = tempfile.mkdtemp()
        try:
            walker = await DirectoryWalker(root=data_dir, bytes_per_file=0)
            self.experiment.walker = walker
            writer = await LocalImageWriter(experiment=self.experiment)
            await self.experiment.set_separate_runs(False)
            await self.experiment.run()

            # Check if the writing coroutine has been attached
            for i in range(self.num_produce):
                foo = op.join(data_dir, 'foo', (await walker.get_dsetname()).format(i))
                bar = op.join(data_dir, 'bar', (await walker.get_dsetname()).format(i))
                self.assertTrue(await walker.exists(foo))
                self.assertTrue(await walker.exists(bar))
        finally:
            self.experiment.walker = None
            shutil.rmtree(data_dir)

    async def test_accumulation(self):
        acc = await LocalAccumulator(experiment=self.experiment)
        await self.experiment.run()

        for acq in self.acquisitions:
            self.assertEqual(await acc.get_items(acq), list(range(self.num_produce)))

        # Test detach
        acc = await LocalAccumulator(experiment=self.experiment)
        await acc.detach(self.acquisitions)
        await self.experiment.run()
        for acq in self.acquisitions:
            self.assertEqual(await acc.get_items(acq), [])

    async def test_attach_num_times(self):
        """An attached addon cannot be attached the second time."""
        addon = await DummyAddon()
        # Does nothing because it's attached during construction
        await addon.attach(self.acquisitions)
        self.assertTrue(addon.is_attached(self.acquisitions))

        # Detach
        await addon.detach(self.acquisitions)
        self.assertFalse(addon.is_attached(self.acquisitions))

        # Second time, cannot be called
        await addon.detach(self.acquisitions)
        self.assertFalse(addon.is_attached(self.acquisitions))


class TestExperimentStates(TestCase):
    def tearDown(self):
        shutil.rmtree(self.data_dir)

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.data_dir = tempfile.mkdtemp()
        self.walker = await DirectoryWalker(root=self.data_dir)

    async def test_experiment_state_normal(self):
        exp = await ExperimentSimple(walker=self.walker)
        self.assertEqual(await exp.get_state(), "standby")
        exp_handle = start(exp.run())
        await asyncio.sleep(0.2)
        self.assertEqual(await exp.get_state(), "running")
        await exp_handle
        self.assertEqual(await exp.get_state(), "standby")
        exp_handle = start(exp.run())
        await asyncio.sleep(0.2)
        self.assertEqual(await exp.get_state(), "running")
        exp_handle.cancel()
        try:
            await exp_handle
        except asyncio.CancelledError:
            self.assertEqual(await exp.get_state(), "cancelled")

    async def test_experiment_exception(self):
        exp = await ExperimentException(walker=self.walker)
        self.assertEqual(await exp.get_state(), "standby")
        with self.assertRaises(Exception):
            await exp.run()
        self.assertEqual(await exp.get_state(), "error")


class TestExperimentLogging(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):
        logging.disable(logging.NOTSET)
        cfg.PROGRESS_BAR = False
        self._visited = 0
        self._acquired = 0
        self._device = MockWalkerDevice()
        self._walker = await RemoteDirectoryWalker(device=self._device)
        foo = await Acquisition(name="foo", producer_corofunc=self.produce, acquire=self.acquire)
        foo.add_consumer(AcquisitionConsumer(self.consume))
        bar = await Acquisition(name="bar", producer_corofunc=self.produce, acquire=self.acquire)
        self._acquisitions = [foo, bar]
        self.num_produce = 2
        self._item = None
        self._experiment = await Experiment(acquisitions=self._acquisitions, walker=self._walker)
        await self._experiment._set_log_level("debug")
        self._devices = [await Shutter(), await LinearMotor(), await Camera()]
        [self._experiment.add_device_to_log(f"Device-{dix}", dev) for dix,
         dev in enumerate(self._devices)]
        await super().asyncSetUp()

    async def asyncTearDown(self) -> None:
        logging.disable(logging.CRITICAL)
        await super().asyncTearDown()

    async def acquire(self):
        self._acquired += 1

    @local
    async def produce(self):
        self._visited += 1
        for i in range(self.num_produce):
            yield np.ones((1,)) * i

    @local
    async def consume(self, producer):
        async for item in producer:
            self._item = item

    async def test_experiment_logging(self) -> None:
        await self._experiment.set_log_devices_at_start(True)
        await self._experiment.set_log_devices_at_start(True)
        _ = await self._experiment.run()
        self.assertEqual(self._visited, len(self._experiment.acquisitions))
        self.assertEqual(self._acquired, len(self._experiment.acquisitions))
        mock_device = self._walker.device.mock_device
        mock_device.register_logger.assert_called()
        mock_device.log.assert_called()
        mock_device.deregister_logger.assert_called()
        mock_device.log_to_json.assert_called()

    async def test_experiment_logging2(self):
        mock_device = self._walker.device.mock_device

        mock_device.reset_mock()
        await self._experiment.set_log_devices_at_start(True)
        await self._experiment.set_log_devices_at_finish(True)
        _ = await self._experiment.run()
        self.assertEqual(mock_device.log_to_json.call_count, 2)

        mock_device.reset_mock()
        await self._experiment.set_log_devices_at_start(False)
        await self._experiment.set_log_devices_at_finish(True)
        _ = await self._experiment.run()
        self.assertEqual(mock_device.log_to_json.call_count, 1)

        mock_device.reset_mock()
        await self._experiment.set_log_devices_at_start(True)
        await self._experiment.set_log_devices_at_finish(False)
        _ = await self._experiment.run()
        self.assertEqual(mock_device.log_to_json.call_count, 1)

        mock_device.reset_mock()
        await self._experiment.set_log_devices_at_start(False)
        await self._experiment.set_log_devices_at_finish(False)
        _ = await self._experiment.run()
        self.assertEqual(mock_device.log_to_json.call_count, 0)

    async def test_device_metadata_is_structured(self):
        device = await MetadataDevice()
        self._experiment._devices_to_log = {"device": device}

        metadata = json.loads(await self._experiment._prepare_metadata_str())

        self.assertEqual(metadata["device"]["value"], {"value": "ready"})
        self.assertEqual(
            metadata["device"]["position"],
            {
                "value": "1 millimeter",
                "target": "2 millimeter",
                "limits": {
                    "lower": {
                        "effective": "-2 millimeter",
                        "user": "-2 millimeter",
                        "external": "-5 millimeter",
                    },
                    "upper": {
                        "effective": "3 millimeter",
                        "user": "3 millimeter",
                        "external": "5 millimeter",
                    },
                },
            },
        )

    async def test_optional_device_logging(self):
        broken_device = await BrokenDevice()
        self._experiment._devices_to_log = {}
        self._experiment._devices_to_log_optional = {}
        self._experiment.add_device_to_log("BrokenDevice", broken_device, optional=False)
        # Test that the experiment fails when a non-optional device is broken
        with self.assertRaises(BrokenDeviceException):
            await self._experiment.run()
        self.assertFalse(any(isinstance(handler, RemoteLoggingHandler)
                             for handler in self._experiment.log.handlers))

        self._experiment._devices_to_log = {}
        self._experiment._devices_to_log_optional = {}
        self._experiment.add_device_to_log("BrokenDevice", broken_device, optional=True)
        # Test that the experiment does not fail when an optional device is broken
        await self._experiment.run()


class TestExperimentLogRemoval(TestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self._root = tempfile.TemporaryDirectory()
        self.addCleanup(self._root.cleanup)
        self._devices = [await Camera(), await LinearMotor()]
        self._experiment = await ExperimentSimple(walker=await DummyWalker(root=self._root.name))
        self._experiment._devices_to_log = {}
        self._experiment._devices_to_log_optional = {}

    async def test_remove_device_logging(self):
        self._experiment.add_device_to_log("device_to_be_removed", self._devices[0])
        self._experiment.add_device_to_log("device_to_be_removed_optional", self._devices[1], optional=True)

        self.assertIn("device_to_be_removed", self._experiment._devices_to_log)
        self.assertIn("device_to_be_removed_optional", self._experiment._devices_to_log_optional)

        self._experiment.remove_device_from_log("device_to_be_removed")
        self.assertNotIn("device_to_be_removed", self._experiment._devices_to_log)

        self._experiment.remove_device_from_log("device_to_be_removed_optional")
        self.assertNotIn("device_to_be_removed_optional", self._experiment._devices_to_log_optional)

        self.assertRaises(ValueError, self._experiment.remove_device_from_log, "device_to_be_removed")
        self.assertRaises(ValueError, self._experiment.remove_device_from_log, "device_to_be_removed_optional")
