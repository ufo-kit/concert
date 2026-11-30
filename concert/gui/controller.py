"""Qt-independent ownership and validation of asynchronous parameter operations."""
import asyncio
import time
import logging
import numpy as np

from concert.base import QuantityValue
from concert.gui.lifecycle import AsyncOwner


UNREAD = object()
LOG = logging.getLogger(__name__)


async def read_result(awaitable, timeout=None):
    """Detect cancellation even when a legacy Concert getter returns None."""
    task = asyncio.ensure_future(awaitable)
    try:
        if timeout is None:
            result = await task
        else:
            done, _ = await asyncio.wait([task], timeout=timeout)
            if not done:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise TimeoutError('Parameter read timed out')
            result = await task
    except asyncio.CancelledError:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise
    if task.cancelling():
        raise asyncio.CancelledError
    return result


async def validate_quantity(param, value):
    """Validate fresh soft limits before submitting a value to the device."""
    value = value.to(param.unit)
    lower, upper = await asyncio.gather(param.get_lower(), param.get_upper())
    if lower is not None and value < lower:
        raise ValueError(f'{value} is below the lower limit {lower}')
    if upper is not None and value > upper:
        raise ValueError(f'{value} is above the upper limit {upper}')
    return value


class ParameterController(AsyncOwner):
    """Own one operation at a time, independently of callers and GUI lifetime.

    Closing or hiding a UI cancels reads, not submitted hardware writes. Shutdown
    waits for writes to finish. Hardware abort remains a separate Concert action.
    Observers receive (event, controller); they must not access deleted widgets.
    """

    def __init__(self, param, read_timeout=None, metadata_timeout=None):
        super().__init__()
        self.param = param
        self.read_timeout = read_timeout
        self.metadata_timeout = metadata_timeout
        self.value = UNREAD
        self.last_read_at = None
        self.target = UNREAD
        self.error = None
        self.metadata_error = None
        self.lower = self.upper = None
        self.limits = {}
        self.written_value = UNREAD
        self.updated_limit = None
        self.operation = None
        self.closed = False
        self._task = None
        self._observers = []

    @property
    def busy(self):
        return self._task is not None and not self._task.done()

    @property
    def help(self):
        return self.param.help or ''

    def subscribe(self, observer):
        self._observers.append(observer)

    def unsubscribe(self, observer):
        if observer in self._observers:
            self._observers.remove(observer)

    def _emit(self, event):
        for observer in tuple(self._observers):
            try:
                observer(event, self)
            except Exception:
                LOG.exception('Parameter observer failed during %s', event)

    def request(self, operation, value=UNREAD):
        """Coalesce all requests while busy; claim ownership before scheduling."""
        loop = self.owning_loop()
        if self.closed or self.busy:
            return None
        if operation not in ('read', 'write', 'limits'):
            raise ValueError('Unknown parameter operation')
        self.operation = operation
        self._task = loop.create_task(self._run(operation, value))
        return self._task

    async def _read_metadata(self):
        readers = {}
        if isinstance(self.param, QuantityValue):
            readers = {name: read_result(getattr(self.param, 'get_' + name)(), self.metadata_timeout)
                       for name in ('lower_user', 'upper_user', 'lower_external', 'upper_external')}
        if self.param.target_readable:
            readers['target'] = read_result(self.param.get_target(), self.metadata_timeout)
        results = await asyncio.gather(*readers.values(), return_exceptions=True)
        self.metadata_error = None
        self.limits = {}
        self.target = UNREAD
        for name, result in zip(readers, results):
            if isinstance(result, BaseException):
                self.metadata_error = (RuntimeError('Metadata read cancelled')
                                       if isinstance(result, asyncio.CancelledError) else result)
            elif name == 'target':
                self.target = result
            else:
                self.limits[name] = result
        for name, combine in (('lower', np.maximum), ('upper', np.minimum)):
            user = self.limits.get(name + '_user', UNREAD)
            external = self.limits.get(name + '_external', UNREAD)
            if user is UNREAD or external is UNREAD:
                continue
            self.limits[name] = (external if user is None else user if external is None else
                                 combine(user.to(self.param.unit).magnitude,
                                         external.to(self.param.unit).magnitude) * self.param.unit)
        self.lower = self.limits.get('lower')
        self.upper = self.limits.get('upper')
        self._emit('metadata')
        if self.metadata_error:
            self._emit('metadata_error')

    async def _run(self, operation, value):
        self.error = None
        self._emit('started')
        try:
            if operation == 'limits':
                if not isinstance(self.param, QuantityValue):
                    raise ValueError('Only quantities have limits')
                if self.param.limits_locked:
                    raise ValueError('Limits are locked')
                name, bound = value
                if name not in ('lower', 'upper'):
                    raise ValueError('Unknown limit')
                await getattr(self.param, 'set_' + name)(bound)
                self.updated_limit = name
                self._emit('limits')
                await self._read_metadata()
            elif operation == 'write':
                if not self.param.writable:
                    raise ValueError('Parameter is read-only')
                if self.param.locked:
                    raise ValueError('Parameter is locked')
                if isinstance(self.param, QuantityValue):
                    value = await validate_quantity(self.param, value)
                await self.param.set(value)
                self.written_value = value
                self._emit('written')
            else:
                value = await read_result(self.param.get(), self.read_timeout)
                # Some Concert getters swallow cancellation and return None.
                if asyncio.current_task().cancelling():
                    raise asyncio.CancelledError
                self.value = value
                self.last_read_at = time.monotonic()
                self.target = UNREAD
                self.metadata_error = None
                self._emit('value')
                await self._read_metadata()
            self.error = None
        except asyncio.CancelledError:
            self._emit('cancelled')
            raise
        except Exception as error:
            self.error = error
            self._emit('error')
        finally:
            self._task = None
            self._emit('finished')

    async def read(self):
        task = self.request('read')
        if task is None and self.busy and self.operation == 'read':
            # Explicit refresh callers can await an automatic/polling read
            # already in progress without submitting a duplicate request.
            task = self._task
        if task is not None:
            await asyncio.shield(task)

    async def write(self, value):
        task = self.request('write', value)
        if task is not None:
            # Cancelling a caller must not implicitly abort a hardware write.
            await asyncio.shield(task)

    def cancel_read(self):
        if self.busy and self.operation == 'read':
            self._task.cancel()

    def close(self):
        self.closed = True
        self.cancel_read()

    async def _shutdown(self):
        self.close()
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)
