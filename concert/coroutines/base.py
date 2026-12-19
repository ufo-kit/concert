import asyncio
import concert.config
import functools
import inspect
import queue
import logging
import time
from concert.config import AIODEBUG
from concert.helpers import PrioItem
from concert.quantities import q


LOG = logging.getLogger(__name__)


async def async_generate(iterable):
    for item in iterable:
        yield item


def get_event_loop():
    """Get asyncio's event loop, creating one if necessary."""
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        pass
    try:
        return asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop


def run_in_loop(coroutine, error_msg_if_running=None):
    """Wrap *coroutine* into a `asyncio.Task`, run it in the current loop, block until it finishes
    and return the result. On KeyboardInterrupt, the task is cancelled. Raise RuntimeError with
    message *error_msg_if_running* in case the loop is already running, otherwise Python will take
    care of the error reporting.
    """
    loop = get_event_loop()
    if error_msg_if_running and loop.is_running():
        raise RuntimeError(error_msg_if_running)
    task = asyncio.ensure_future(coroutine, loop=loop)

    try:
        result = loop.run_until_complete(task)
        return result
    except KeyboardInterrupt:
        LOG.log(
            AIODEBUG,
            "KeyboardInterrupt in `%s', cancelling",
            task.get_coro().__qualname__
        )
        task.cancel()


async def run_in_executor(func, *args):
    r"""Run a blocking function *func* with signature func(\*args) in an executor. If
    run_in_executor() is cancelled, it blocks until *func* finishes so that all resources are in
    consistent state.
    """
    __tracebackhide__ = True

    loop = asyncio.get_running_loop()
    future = loop.run_in_executor(None, func, *args)

    try:
        # Shield makes sure future isn't cancelled when we are cancelled, then we can wait for it in
        # the except block
        return await asyncio.shield(future)
    except asyncio.CancelledError:
        # Wait for the future to finish even if we are cancelled.
        LOG.log(AIODEBUG, "CancelledError in run_in_executor, cancelling `%s'", func.__name__)
        await future
        raise


def start(awaitable):
    """Wrap *awaitable* into a task and start its execution right away. The returned task will also
    be cancellable by ctrl-k.
    """
    if hasattr(awaitable, '_is_concert_task'):
        # Do not nest tasks
        return awaitable

    awaited = False

    # Wrap *awaitable* into another one which catches KeyboardInterrupt, so that when we are on
    # IPython 8.5+ and have a blocking call inside *awaitable* we won't crash, see
    # https://github.com/ipython/ipython/issues/13737 for proper fix in future IPython versions.
    async def wrapper_coro():
        # Tell IPython not to print this frame
        __tracebackhide__ = True
        nonlocal awaited

        try:
            return await awaitable
        except KeyboardInterrupt as key_interrupt:
            name = awaitable.__qualname__ if hasattr(awaitable, '__qualname__') else awaitable
            LOG.debug("KeyboardInterrupt in start `%s'", name)
            raise asyncio.CancelledError from key_interrupt
        finally:
            awaited = True

    # Pathological case of cancelling the returned task immediately in which case the wrapper_coro()
    # wouldn't be called and thus *awaitable* wouldn't be awaited and we'd get "awaitable was never
    # awaited" warning. To avoid that we wrap the *awaitable* into a task and cancel it immediately.
    # NOTE: We cannot create an extra wrapping task early in start() and wait for it in
    # wrapper_coro() because if the awaitable contained blocking code and KeyboardInterrupt came, it
    # would be thrown into ipython after start() and before the prompt return, thus it wouldn't deal
    # with the above-mentioned IPython issue.
    def callback(task):
        if not awaited:
            LOG.debug('start() has not awaited awaitable, creating and cancelling a dummy task')
            # NOTE: Create and cancel a dummy task which will make sure that the loop will advance
            # the coroutine. Alternatively, we could use awaitable.send(None) to advance it
            # ourselves but that would limit start() to be used only with coroutines, so if the
            # dummy task approach doesn't cause trouble it can stay, otherwise try the send().
            dummy = asyncio.ensure_future(awaitable)
            dummy.cancel()

    wrapped_coroutine = wrapper_coro()

    # Keep the names
    orig_coro = None
    if inspect.iscoroutine(awaitable):
        orig_coro = awaitable
    elif isinstance(awaitable, asyncio.Task):
        orig_coro = awaitable._coro
    if orig_coro:
        wrapped_coroutine.__name__ = orig_coro.__name__
        wrapped_coroutine.__qualname__ = orig_coro.__qualname__

    task = asyncio.ensure_future(wrapped_coroutine)
    task._is_concert_task = True
    task.add_done_callback(callback)

    return task


def background(corofunc):
    """Same as :func:`.start`, just meant to be used as a decorator."""
    @functools.wraps(corofunc)
    def inner(*args, **kwargs):
        return start(corofunc(*args, **kwargs))

    return inner


async def ensure_coroutine(func, *args, **kwargs):
    r"""func(\*args, \*\*kwargs) returns an awaitable which is wrapped here into a real coroutine.
    This is useful for turuning futures from other libraries, like Tango, into real coroutines.
    """
    return await func(*args, **kwargs)


def broadcast(producer, *consumers):
    """
    broadcast(producer, *consumers)

    Feed *producer* to all *consumers*.
    """
    loop = get_event_loop()
    next_val = loop.create_future()
    consumed = loop.create_future()
    stop = object()
    num_consumers = len(consumers)
    used = num_consumers

    async def produce():
        try:
            async for elem in producer:
                if not next_val.cancelled():
                    next_val.set_result(elem)
                await consumed
                if not num_consumers:
                    break
            if not next_val.cancelled():
                next_val.set_result(stop)
        except Exception as e:
            LOG.warning(f"Exception `{e}' in broadcast")
            # Make sure the duplicates stop even if there is an exception
            if not next_val.cancelled():
                next_val.set_result(stop)
            raise

    async def duplicate():
        nonlocal next_val, consumed, used, num_consumers
        try:
            while True:
                val = await next_val
                if val is stop:
                    return
                yield val
                used -= 1
                if not used:
                    if not consumed.cancelled():
                        consumed.set_result(None)
                        consumed = loop.create_future()
                        next_val = loop.create_future()
                    used = num_consumers
                else:
                    await consumed
        finally:
            # Our consumer called break in its async for, remove it from waiting list
            num_consumers -= 1
            used -= 1
            if not used:
                if not consumed.cancelled():
                    consumed.set_result(None)
                    consumed = loop.create_future()
                    next_val = loop.create_future()
                used = num_consumers

    started = [produce()]
    for consumer in consumers:
        started.append(consumer(duplicate()))

    return started


async def feed_queue(producer, func, *args):
    r"""Feed function *func* with items from *producer* in a separete thread. The signatute must be
    func(queue, \*args) where elements in the queue are instances of
    :class:`concert.helpers.PrioItem`.
    """
    loop = asyncio.get_running_loop()
    pqueue = queue.PriorityQueue()

    try:
        future = loop.run_in_executor(None, func, pqueue, *args)
        prio = 1
        async for item in producer:
            pqueue.put(PrioItem(priority=prio, data=item))
            prio += 1
    except (asyncio.CancelledError, KeyboardInterrupt) as e:
        LOG.log(concert.config.AIODEBUG, f'feed_queue cancelled by exception {type(e)}')
        # Highest priority, effectively cancel processing of everything in the queue
        prio = 0
        raise
    finally:
        LOG.log(concert.config.AIODEBUG, f'feed_queue finished with priority {prio}')
        pqueue.put(PrioItem(priority=prio, data=None))
        await future


async def wait_until(condition, sleep_time=1e-1 * q.s, timeout=None):
    """Wait until a callable *condition* returns True. *sleep_time* is the time to sleep
    between consecutive checks of *condition*. If *timeout* is given and the *condition* doesn't
    return True within the time specified by it a :class:`.WaitingError` is raised.
    """
    sleep_time = sleep_time.to(q.s).magnitude
    if timeout:
        start = time.time()
        timeout = timeout.to(q.s).magnitude

    while not await condition():
        if timeout and time.time() - start > timeout:
            raise WaitError('Waiting timed out')
        await asyncio.sleep(sleep_time)


class WaitError(Exception):

    """Raised on busy waiting timeouts"""

    pass
