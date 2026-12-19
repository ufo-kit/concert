import asyncio
import concert
import os
import shutil
import tempfile
import logging
import unittest
import numpy as np
from typing import Tuple
from time import time
from unittest.mock import AsyncMock, patch
from concert.base import StateError, TransitionNotAllowed
from concert.storage import DirectoryWalker
from concert.experiments.base import Experiment as BaseExperiment, Acquisition, local
from concert.experiments.base import Consumer as AcquisitionConsumer
from concert.tests import TestCase as BaseTestCase, slow
from concert.directors.dummy import Director
from concert.directors.base import Director as BaseDirector, FixedIterationDirector
from concert.directors.scanning import XYScan
from concert.devices.motors.dummy import LinearMotor
from concert.quantities import q
from concert.storage import RemoteDirectoryWalker
from concert.tests.util.mocks import MockWalkerDevice


LOG = logging.getLogger(__name__)
concert.config.PROGRESS_BAR = False


class Experiment(BaseExperiment):
    """
    Simple Experiment for tests, that produces one random image (100 x 100) within a acquisition
    *test*.
    """
    async def __ainit__(self, *, walker, separate_runs, **kwargs):
        acquisition = await Acquisition(name="test", producer_corofunc=self._frame_producer)
        await super().__ainit__(acquisitions=[acquisition], walker=walker,
                                separate_runs=separate_runs)

    @local
    async def _frame_producer(self):
        yield np.random.random((100, 100))


class ResultExperiment(Experiment):
    async def __ainit__(self, **kwargs):
        self.completed_iterations = 0
        await super().__ainit__(**kwargs)

    @local
    async def _frame_producer(self):
        yield np.random.random((100, 100))
        self.completed_iterations += 1
        self.ready_to_prepare_next_outer_loop.set()


class BrokenExperiment(Experiment):
    """
    Experiment, that causes an exception within the acquisition call.
    """
    @local
    async def _frame_producer(self):
        yield None
        raise Exception("Experiment broken")


class FailingExperiment(Experiment):
    """Experiment used to exercise cleanup through a complete director stack."""

    async def __ainit__(self, *, walker, separate_runs, failure_stage, **kwargs):
        self.failure_stage = failure_stage
        self.events = []
        acquisition = await Acquisition(name="test", producer_corofunc=self._frame_producer)
        await super().__ainit__(acquisitions=[acquisition], walker=walker,
                                separate_runs=separate_runs, **kwargs)

    @local
    async def _frame_producer(self):
        yield np.ones((1, 1))
        if self.failure_stage == "acquisition":
            raise RuntimeError("Acquisition failed")

    async def early_prepare(self):
        self.events.append("early_prepare")
        if self.failure_stage == "early_prepare":
            raise RuntimeError("Early preparation failed")

    async def prepare(self):
        self.events.append("prepare")
        if self.failure_stage == "prepare":
            raise RuntimeError("Preparation failed")

    async def finish(self):
        self.events.append("finish")
        if self.failure_stage == "finish":
            raise RuntimeError("Finish failed")

    async def late_finish(self):
        self.events.append("late_finish")
        if self.failure_stage == "late_finish":
            raise RuntimeError("Late finish failed")


class EarlyReadyExperiment(Experiment):
    """
    An experiment, that sets the ready_to_prepare_next_sample and then waits for two seconds within
    the acquisition.
    """
    async def __ainit__(self, *, walker, separate_runs, set_ready, **kwargs):
        await super().__ainit__(walker=walker, separate_runs=separate_runs, **kwargs)
        self._set_ready = set_ready
        self.ready_time = {}
        self.acq_finished_time = {}

    @local
    async def _frame_producer(self):
        yield np.random.random((100, 100))
        if self._set_ready:
            self.ready_to_prepare_next_sample.set()
        self.ready_time[await self.get_iteration()] = time()
        await asyncio.sleep(2)
        self.acq_finished_time[await self.get_iteration()] = time()


class TimeLoggingDirector(FixedIterationDirector):
    """
    Director with two (identical) iterations.
    The _prepare_run() stores the time when it is called.
    """
    async def __ainit__(self, *, experiment, **kwargs):
        await super().__ainit__(experiment=experiment)
        self.preparation_time = {}

    async def _get_number_of_iterations(self) -> int:
        return 2

    async def _prepare_run(self, iteration: int):
        self.preparation_time[iteration] = time()


class TestCase(BaseTestCase):
    """
    Test case that sets up a walker, runs self.director and deletes the data in the walker
     at the end.
    """
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self._data_dir = tempfile.mkdtemp()
        self.walker = await DirectoryWalker(root=self._data_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self._data_dir)


class ResultLimitedDirector(BaseDirector):
    async def __ainit__(self, *, experiment):
        self.prepared_iterations = []
        await super().__ainit__(experiment=experiment)

    async def has_next_iteration(self, iteration: int) -> bool:
        return self._experiment.completed_iterations < 2

    async def _prepare_run(self, iteration: int):
        self.prepared_iterations.append(iteration)


class RuntimeControlledDirectorTest(TestCase):
    async def test_stops_when_runtime_condition_is_satisfied(self):
        experiment = await ResultExperiment(walker=self.walker, separate_runs=False)
        director = await ResultLimitedDirector(experiment=experiment)

        await director.run()

        self.assertEqual(await experiment.get_iteration(), 2)
        self.assertEqual(await director.get_current_iteration(), 1)
        self.assertEqual(director.prepared_iterations, [0, 1])

    async def test_lifecycle_parameters_are_read_only_while_paused(self):
        experiment = await Experiment(walker=self.walker, separate_runs=False)
        director = await Director(experiment=experiment, num_iterations=1)
        await director.pause()
        run = director.run()
        for _ in range(100):
            if await director.get_state() == "paused":
                break
            await asyncio.sleep(0.01)
        self.assertEqual("paused", await director.get_state())

        updates = (
            ("set_separate_runs", False),
            ("set_name_fmt", "scan_{:03d}"),
            ("set_iteration", 7),
            ("set_log_file_prefix", "scan"),
            ("set_log_devices_at_start", False),
            ("set_log_devices_at_finish", False),
        )
        for setter_name, value in updates:
            with self.subTest(parameter=setter_name):
                with self.assertRaises(TransitionNotAllowed):
                    await getattr(director, setter_name)(value)

        await director.resume()
        await run
        self.assertEqual("standby", await director.get_state())


@slow
class DirectorTest(TestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.experiment = await Experiment(walker=self.walker, separate_runs=False)
        self.director = await Director(experiment=self.experiment, num_iterations=5)
        await self.director.run()

    async def test_final_state(self):
        self.assertEqual(await self.director.get_state(), "standby")
        self.assertEqual(await self.experiment.get_iteration(), 5)

    async def test_run_iteration_does_not_overwrite_current_iteration(self):
        self.assertEqual(await self.director.get_iteration(), 1)
        self.assertEqual(await self.director.get_current_iteration(), 4)
        self.assertEqual(await self.director.get_current_iteration_name(), "iteration_0004")

        metadata_iterations = []
        prepare_metadata = self.director._prepare_metadata_str

        async def record_metadata_iterations():
            metadata_iterations.append((
                await self.director.get_iteration(),
                await self.director.get_current_iteration(),
                await self.director.get_current_iteration_name(),
            ))
            return await prepare_metadata()

        with patch.object(self.director, "_prepare_metadata_str", record_metadata_iterations):
            await self.director.run()

        self.assertEqual(metadata_iterations[0], (1, 4, "iteration_0004"))
        self.assertEqual(await self.director.get_iteration(), 2)
        self.assertEqual(await self.director.get_current_iteration(), 4)

    async def test_constructor_arguments_are_forwarded(self):
        director = await Director(experiment=self.experiment, num_iterations=0,
                                  name_fmt="director_{:03d}")
        self.assertEqual("director_{:03d}", await director.get_name_fmt())

    async def test_walker_defaults_to_experiment_walker(self):
        director = await Director(experiment=self.experiment, num_iterations=0)
        self.assertIs(director.walker, self.experiment.walker)

    async def test_walker_can_be_overridden(self):
        walker = await DirectoryWalker(root=self._data_dir)
        director = await Director(experiment=self.experiment, num_iterations=0, walker=walker)
        self.assertIs(director.walker, walker)


@slow
class DirectorTestBrokenExperiment(TestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.experiment = await BrokenExperiment(walker=self.walker, separate_runs=False)
        self.director = await Director(experiment=self.experiment, num_iterations=5)

    async def test_final_state(self):
        try:
            # This whill cause an expected exception
            await self.director.run()
        except Exception as e:
            LOG.info(e)
        self.assertEqual(await self.director.get_state(), "error")

    async def test_walker_is_reset_after_acquisition_failure(self):
        with self.assertRaises(StateError):
            await self.director.run()

        self.assertEqual(await self.walker.get_current(), await self.walker.get_root())
        self.assertEqual(await self.experiment.get_state(), "error")


class DirectorCleanupTest(TestCase):
    async def _run_failing_stack(self, failure_stage):
        experiment = await FailingExperiment(
            walker=self.walker,
            separate_runs=False,
            failure_stage=failure_stage,
        )
        director = await Director(experiment=experiment, num_iterations=1)

        with self.assertRaises(StateError):
            await director.run()

        self.assertEqual(await self.walker.get_current(), await self.walker.get_root())
        self.assertEqual(await director.get_state(), "error")
        self.assertFalse(await experiment.get_separate_runs())
        return experiment

    async def test_walker_is_reset_after_early_prepare_failure(self):
        experiment = await self._run_failing_stack("early_prepare")
        self.assertEqual(["early_prepare"], experiment.events)

    async def test_walker_is_reset_after_prepare_failure(self):
        experiment = await self._run_failing_stack("prepare")
        self.assertEqual(["early_prepare", "prepare", "finish", "late_finish"],
                         experiment.events)

    async def test_walker_is_reset_after_acquisition_failure(self):
        experiment = await self._run_failing_stack("acquisition")
        self.assertEqual(["early_prepare", "prepare", "finish", "late_finish"],
                         experiment.events)

    async def test_walker_is_reset_after_finish_failure(self):
        experiment = await self._run_failing_stack("finish")
        self.assertEqual(["early_prepare", "prepare", "finish"], experiment.events)

    async def test_walker_is_reset_after_late_finish_failure(self):
        experiment = await self._run_failing_stack("late_finish")
        self.assertEqual(["early_prepare", "prepare", "finish", "late_finish"],
                         experiment.events)

    async def test_walker_is_reset_after_logging_failure(self):
        experiment = await FailingExperiment(
            walker=self.walker,
            separate_runs=False,
            failure_stage="none",
        )
        director = await Director(experiment=experiment, num_iterations=1)
        handlers_before = list(experiment.log.handlers)

        with patch.object(
            experiment,
            "_prepare_metadata_str",
            new=AsyncMock(side_effect=RuntimeError("Metadata logging failed")),
        ), self.assertRaises(StateError):
            await director.run()

        self.assertEqual(await self.walker.get_current(), await self.walker.get_root())
        self.assertEqual(await director.get_state(), "error")
        self.assertEqual(handlers_before, experiment.log.handlers)


@slow
class EarlyFinishExperiment(TestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.experiment = await EarlyReadyExperiment(walker=self.walker,
                                                     separate_runs=False,
                                                     set_ready=True)
        self.director = await TimeLoggingDirector(experiment=self.experiment)
        await self.director.run()

    async def test_early_prepare_time(self):
        """
        Tests if the time, when the ready_to_prepare_next_sample was set is similar to the time when
        the prepare_next_sample was called.
        """
        self.assertAlmostEqual(self.experiment.ready_time[0],
                               self.director.preparation_time[1],
                               delta=0.2)


@slow
class NotEarlyFinishExperiment(TestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.experiment = await EarlyReadyExperiment(walker=self.walker,
                                                     separate_runs=False,
                                                     set_ready=False)
        self.director = await TimeLoggingDirector(experiment=self.experiment)
        await self.director.run()

    async def test_prepare_time(self):
        """
        Tests if the time of the preparation of iteration 1 corresponds to the time when the
        acquisition of the run 0 is similar.
        """
        self.assertAlmostEqual(self.experiment.acq_finished_time[0],
                               self.director.preparation_time[1],
                               delta=0.2)


@slow
class XYScanDirectorTest(TestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.experiment = await Experiment(walker=self.walker, separate_runs=False)
        self.x_motor = await LinearMotor()
        self.y_motor = await LinearMotor()
        self.director = await XYScan(experiment=self.experiment,
                                     x_motor=self.x_motor,
                                     y_motor=self.y_motor,
                                     x_min=0 * q.mm,
                                     x_max=10 * q.mm,
                                     x_step=2.5 * q.mm,
                                     y_min=0 * q.mm,
                                     y_max=10 * q.mm,
                                     y_step=2.5 * q.mm)
        await self.director.run()

    async def test_final_state(self):
        self.assertEqual(await self.director.get_state(), "standby")


class TestableLoggingDirector(FixedIterationDirector):
    """Defines testable director to repeat a given number of experiments, so that some reasonable
    assertions can be made on the logging behavior"""

    _num_iter: int
    _iter_name: str

    async def __ainit__(self, *, experiment: Experiment, num_iter: int, iter_name: str, **kwargs) -> None:
        self._num_iter = num_iter
        self._iter_name = iter_name
        await super().__ainit__(experiment=experiment)

    async def _get_number_of_iterations(self) -> int:
        return self._num_iter

    async def _prepare_run(self, iteration: int) -> None:
        self.log.info(f"Preparing iteration: {iteration}")

    async def _get_iteration_name(self, iteration: int) -> str:
        return f"{self._iter_name}_{iteration:04d}"

    async def get_iteration_name(self, iteration: int) -> str:
        return await self._get_iteration_name(iteration)

    async def get_iteration(self) -> int:
        return await self._get_current_iteration()


class TestDirectorLogging(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):
        logging.disable(logging.NOTSET)
        self._visited = 0
        self._acquired = 0
        self._root = os.path.join(tempfile.gettempdir(), f"concert-remote-{id(self)}")
        self.assertFalse(os.path.exists(self._root))
        self._director_iter = 3
        self._device = MockWalkerDevice(root=self._root)
        self._walker = await RemoteDirectoryWalker(device=self._device, root=self._root)
        foo = await Acquisition(name="foo", producer_corofunc=self.produce)
        foo.add_consumer(AcquisitionConsumer(self.consume)), Tuple
        bar = await Acquisition(name="bar", producer_corofunc=self.produce)
        self._acquisitions = [foo, bar]
        self.num_produce = 2
        self._item = None
        self._experiment = await BaseExperiment(acquisitions=self._acquisitions,
                                                walker=self._walker)
        await self._experiment._set_log_level("debug")
        self._direxp = await TestableLoggingDirector(experiment=self._experiment,
                                                     num_iter=self._director_iter, iter_name="iter")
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

    async def test_director_logging(self) -> None:
        _ = await self._direxp.run()
        mock_device = self._walker.device.mock_device
        mock_device.exists.assert_called()
        self.assertIn(
            ("TestableLoggingDirector", str(logging.NOTSET), "director.log"),
            [call.args[0] for call in mock_device.register_logger.call_args_list],
        )
        mock_device.log.assert_called()
        mock_device.deregister_logger.assert_called()
        metadata_filenames = [call.args[0][1] for call in mock_device.log_to_json.call_args_list]
        self.assertIn("director_start.json", metadata_filenames)
        self.assertIn("director_finish.json", metadata_filenames)
