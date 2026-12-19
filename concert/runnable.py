"""Managed execution with per-run storage, logging, and lifecycle hooks."""

import ast
import asyncio
import json
import logging
import numbers
import os
import time

from concert.base import Parameter, Parameterizable, Quantity, RunnableParameterizable, Selection, \
    StateError, TargetAccessError
from concert.helpers import get_basename
from concert.quantities import q


LOG = logging.getLogger(__name__)


def _normalize_exclusions(value):
    if isinstance(value, str):
        return {value}
    return set(value)


async def _convert_metadata_value(param, value):
    """Convert a serialized metadata value back to a value accepted by *param*."""
    if not isinstance(value, str):
        return value

    descriptor = getattr(param, '_parameter', None)
    if isinstance(descriptor, Quantity):
        if value == 'None':
            return None
        return q.Quantity(value)

    if isinstance(descriptor, Selection):
        if value in param.values:
            return value
        for candidate in param.values:
            if str(candidate) == value:
                return candidate
        return value

    current = await param.get()
    if isinstance(current, str):
        return value
    if isinstance(current, bool):
        lowered = value.strip().lower()
        if lowered in ('true', '1', 'yes', 'on'):
            return True
        if lowered in ('false', '0', 'no', 'off'):
            return False
        raise ValueError(f"Cannot convert `{value}' to bool for parameter `{param.name}'")
    if isinstance(current, numbers.Integral):
        return int(value)
    if isinstance(current, numbers.Real):
        return float(value)
    if isinstance(current, numbers.Complex):
        return complex(value)

    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


class ManagedRunnable(RunnableParameterizable):
    """A runnable with preparation, finalization, and optional recorded output.

    With a *walker*, each run can have its own directory, log, and device metadata.
    ``state`` covers the entire lifecycle, including preparation and cleanup.

    Recorded metadata snapshots can be restored with :meth:`load_parameters`.
    Parameters listed in :attr:`exclude_from_restore` are left unchanged during
    restoration.
    """

    separate_runs = Parameter(help="Store each run in a separate directory")
    name_fmt = Parameter(help="Directory name format for each run")
    iteration = Parameter(help="Index of the next run")
    current_name = Parameter(help="Name of the current run")
    log_file_prefix = Parameter()
    log_level = Selection(['critical', 'error', 'warning', 'info', 'debug'])
    log_devices_at_start = Parameter()
    log_devices_at_finish = Parameter()
    exclude_from_restore = []

    async def __ainit__(self, *, walker=None, separate_runs=True,
                        name_fmt='run_{:>04}', **kwargs):
        self._log_file_prefix = None
        self.log = LOG
        self._devices_to_log = {}
        self._devices_to_log_optional = {}
        self._log_devices_at_start = None
        self._log_devices_at_finish = None
        self.ready_to_prepare_next_outer_loop = asyncio.Event()

        # Retained for compatibility with existing experiment subclasses.
        self.ready_to_prepare_next_sample = self.ready_to_prepare_next_outer_loop
        await super().__ainit__(**kwargs)
        self.walker = walker
        await self.set_log_file_prefix("runnable")
        await self.set_log_devices_at_start(True)
        await self.set_log_devices_at_finish(True)
        self._separate_runs = separate_runs
        self._name_fmt = name_fmt
        self._current_name = ""
        self._run_iteration = 0

        if separate_runs and walker:
            # Find an unused run directory rather than overwrite existing data.
            while await self.walker.exists(self._name_fmt.format(self._run_iteration)):
                self._run_iteration += 1

    async def _get_iteration(self):
        return self._run_iteration

    async def _set_iteration(self, iteration):
        self._run_iteration = iteration

    async def _get_current_name(self):
        return self._current_name

    async def _get_separate_runs(self):
        return self._separate_runs

    async def _set_separate_runs(self, separate_runs):
        self._separate_runs = separate_runs

    async def _get_name_fmt(self):
        return self._name_fmt

    async def _set_name_fmt(self, fmt):
        self._name_fmt = fmt

    async def _set_log_devices_at_start(self, log):
        self._log_devices_at_start = bool(log)

    async def _get_log_devices_at_start(self):
        return self._log_devices_at_start

    async def _set_log_devices_at_finish(self, log):
        self._log_devices_at_finish = bool(log)

    async def _get_log_devices_at_finish(self):
        return self._log_devices_at_finish

    async def _get_log_level(self):
        return logging.getLevelName(self.log.getEffectiveLevel()).lower()

    async def _set_log_level(self, level):
        self.log.setLevel(level.upper())

    async def early_prepare(self):
        """Configure the runnable before logging starts."""
        pass

    async def prepare(self):
        """Prepare the operation after initial metadata has been recorded."""
        pass

    async def finish(self):
        """Finalize the operation before recording final metadata."""
        pass

    async def late_finish(self):
        """Finalize the run after recording final metadata."""
        pass

    def add_device_to_log(self, name: str, device: 'concert.devices.base.Device', optional=False):
        """Add a device to the metadata snapshots.

        If *optional* is True, metadata read failures are logged rather than raised.
        """
        if optional:
            self._devices_to_log_optional[name] = device
        else:
            self._devices_to_log[name] = device

    async def _apply_parameter_metadata(self, target, data, exclude=()):
        if not isinstance(data, dict):
            return

        excluded = set(exclude)
        for name, raw_value in data.items():
            if name in excluded:
                continue
            if isinstance(raw_value, dict):
                if 'value' not in raw_value:
                    continue
                raw_value = raw_value['value']

            if name not in target:
                self.log.warning(f"Parameter `{name}' from metadata file not found, skipping")
                continue

            param = target[name]
            if not param.writable:
                continue

            value = await _convert_metadata_value(param, raw_value)
            await param.set(value)

    async def load_parameters(self, filename, *, exclude=None):
        """Restore parameter values from a JSON metadata snapshot.

        *filename* points to a JSON file written by the metadata logging (for
        example ``experiment_start.json``). Parameters stored under
        ``runnable`` are restored on the runnable itself and device entries are
        restored on devices registered with :meth:`add_device_to_log`.

        Only existing, writable parameters are changed. Unknown parameters and
        devices are skipped with a warning, read-only parameters (such as
        ``state`` or ``current_name``) are ignored. Relative paths that do not
        exist from the current working directory are also resolved against the
        walker's current directory.

        Parameters can be excluded from restoring by listing their names in
        *exclude* or in the ``exclude_from_restore`` list. The attribute can be
        defined on a class or changed on a single instance at runtime, for
        example ``motor.exclude_from_restore = ['position']`` or
        ``motor.exclude_from_restore.append('position')`` to prevent that motor
        from being moved. Device parameters passed to *exclude* are addressed
        as ``device_name.parameter_name``.

        .. warning::

            All logged device parameters are restored unless excluded. This can
            trigger physical actions, for example moving a motor when its
            ``position`` parameter is restored.
        """
        path = os.path.expanduser(os.fspath(filename))
        if not os.path.isabs(path) and not os.path.exists(path) and self.walker:
            try:
                candidate = os.path.join(await self.walker.get_current(), path)
                if os.path.exists(candidate):
                    path = candidate
            except Exception:
                pass

        with open(path, encoding='utf-8') as stream:
            metadata = json.load(stream)

        if isinstance(exclude, str):
            exclude = (exclude,)
        runnable_exclude = _normalize_exclusions(getattr(self, 'exclude_from_restore', ()))
        device_excludes = {}
        for entry in exclude or ():
            if '.' in entry:
                device_name, param_name = entry.split('.', 1)
                device_excludes.setdefault(device_name, set()).add(param_name)
            else:
                runnable_exclude.add(entry)

        await self._apply_parameter_metadata(
            self,
            metadata.get('runnable', {}),
            exclude=runnable_exclude,
        )

        devices = dict(self._devices_to_log_optional)
        devices.update(self._devices_to_log)
        for name, device_data in metadata.items():
            if name == 'runnable':
                continue

            device = devices.get(name)
            if device is None:
                candidate = getattr(self, name, None)
                if isinstance(candidate, Parameterizable):
                    device = candidate
            if device is None:
                self.log.warning(f"Device `{name}' from metadata file not found, skipping")
                continue

            excluded = set(device_excludes.get(name, ()))
            excluded.update(_normalize_exclusions(getattr(device, 'exclude_from_restore', ())))
            await self._apply_parameter_metadata(device, device_data, exclude=excluded)

    async def restore_parameters(self, filename, *, exclude=None):
        """Alias for :meth:`load_parameters`."""
        await self.load_parameters(filename, exclude=exclude)

    async def _prepare_metadata_str(self) -> str:
        """Serialize runnable parameters and registered device metadata."""
        async def get_parameter_data(parameter):
            param_data: dict[str, object] = {"value": str(await parameter.get())}
            if parameter.target_readable:
                try:
                    param_data["target"] = str(await parameter.get_target())
                except TargetAccessError:
                    pass

            try:
                param_data["limits"] = {
                    "lower": {
                        "effective": str(await parameter.get_lower()),
                        "user": str(await parameter.get_lower_user()),
                        "external": str(await parameter.get_lower_external()),
                    },
                    "upper": {
                        "effective": str(await parameter.get_upper()),
                        "user": str(await parameter.get_upper_user()),
                        "external": str(await parameter.get_upper_external()),
                    },
                }
            except AttributeError:
                pass
            return param_data

        metadata = {}
        runnable_params = {}
        for param in self:
            runnable_params[param.name] = str(await param.get())
        metadata["runnable"] = runnable_params
        for name, device in self._devices_to_log.items():
            device_data = {}
            for param in device:
                device_data[param.name] = await get_parameter_data(param)
            metadata[name] = device_data

        for name, device in self._devices_to_log_optional.items():
            device_data = {}
            for param in device:
                try:
                    device_data[param.name] = await get_parameter_data(param)
                except Exception as e:
                    self.log.info(f"Error while logging optional device {name}")
                    self.log.info(e)
            metadata[name] = device_data
        return json.dumps(metadata, indent=4)

    async def _get_log_file_prefix(self):
        return self._log_file_prefix

    async def _set_log_file_prefix(self, prefix: str):
        self._log_file_prefix = str(prefix)

    def _execute(self):
        return asyncio.ensure_future(self._run_lifecycle())

    async def _run_lifecycle(self):
        self.ready_to_prepare_next_outer_loop.clear()
        start_time = time.time()
        handler = None
        descended = False
        lifecycle_started = False
        finalization_error = None
        iteration = await self.get_iteration()
        separate_runs = await self.get_separate_runs()

        try:
            await self.early_prepare()
            if self.walker:
                if separate_runs:
                    await self.walker.descend((await self.get_name_fmt()).format(iteration))
                    descended = True
                if await self.walker.exists():
                    handler = await self.walker.register_logger(
                        logger_name=self.__class__.__name__,
                        log_level=logging.NOTSET,
                        file_name=f"{await self.get_log_file_prefix()}.log"
                    )
                    self.log.addHandler(handler)
                    if await self.get_log_devices_at_start():
                        log_metadata = await self._prepare_metadata_str()
                        await self.walker.log_to_json(
                            payload=log_metadata,
                            filename=f"{await self.get_log_file_prefix()}_start.json"
                        )
                self._current_name = get_basename(await self.walker.get_current())
            self.log.info(await self.info_table)
            for name, device in self._devices_to_log.items():
                self.log.info(f"Device {name}:")
                self.log.info(await device.info_table)
            LOG.debug('Run with iteration %d start', iteration)

            lifecycle_started = True
            await self.prepare()
            await self._run()
        finally:
            if lifecycle_started:
                try:
                    await self.finish()
                    if self.walker:
                        if await self.get_log_devices_at_finish():
                            log_metadata = await self._prepare_metadata_str()
                            await self.walker.log_to_json(
                                payload=log_metadata,
                                filename=f"{await self.get_log_file_prefix()}_finish.json"
                            )
                    await self.late_finish()
                except Exception as e:
                    LOG.warning(f"Error `{e}' while finalizing run().")
                    finalization_error = StateError('error', msg=str(e))
            try:
                self.ready_to_prepare_next_outer_loop.set()
                if descended:
                    await self.walker.ascend()
                LOG.debug('Run iteration %d duration: %.2f s',
                          iteration, time.time() - start_time)
                if handler:
                    self.log.removeHandler(handler)
                    await handler.aclose()
                if lifecycle_started:
                    await self.set_iteration(iteration + 1)
            except Exception as e:
                LOG.warning(f"Error `{e}' while cleaning up run().")
                if finalization_error is None:
                    finalization_error = StateError('error', msg=str(e))
            if finalization_error is not None:
                raise finalization_error
