"""Lightweight Qt-like signals for Concert.

Signals are declared as class attributes and bound lazily per instance. They support
plain callables, bound methods and coroutine listeners.
"""
import asyncio
import inspect
import logging
import threading
import weakref
from typing import Any, Callable, Optional

LOG = logging.getLogger(__name__)


class _Connection:
    """A connection between a signal and a listener."""

    def __init__(self, receiver, listener, func, weak):
        self._receiver_ref = None
        self._receiver = None
        self._listener = None
        self._func = func
        self._method_name = None

        if weak and receiver is not None:
            try:
                self._receiver_ref = weakref.ref(receiver)
            except TypeError:
                pass

        if self._receiver_ref is not None:
            if func is not None:
                # Reconstruct the bound method from the weak receiver at emit time.
                self._listener = None
            elif self._builtin_bound_to(listener, receiver):
                # Built-in bound methods have no __func__; keep only the method
                # name and reconstruct the bound method from the weak receiver.
                self._method_name = listener.__name__
                self._listener = None
            else:
                self._listener = listener
            return

        self._receiver = receiver
        self._listener = listener

    @staticmethod
    def _builtin_bound_to(listener, receiver):
        return (getattr(listener, "__self__", None) is receiver
                and getattr(listener, "__func__", None) is None
                and getattr(listener, "__name__", None) is not None)

    def alive(self):
        if self._receiver_ref is None:
            return True
        return self._receiver_ref() is not None

    def receiver_is(self, receiver):
        if self._receiver_ref is not None:
            connection_receiver = self._receiver_ref()
        else:
            connection_receiver = self._receiver
        return connection_receiver is receiver

    def get_listener(self):
        if self._receiver_ref is not None:
            receiver = self._receiver_ref()
            if receiver is None:
                return None
            if self._func is not None:
                return self._func.__get__(receiver, type(receiver))
            if self._method_name is not None:
                return getattr(receiver, self._method_name)
        return self._listener

    def listener_matches(self, listener, func):
        if func is not None and self._func is not None:
            return self._func == func
        if self._func is not None and self._func == listener:
            return True
        if self._method_name is not None:
            listener_self = getattr(listener, "__self__", None)
            return (listener_self is not None
                    and self.receiver_is(listener_self)
                    and getattr(listener, "__func__", None) is None
                    and getattr(listener, "__name__", None) == self._method_name)
        if self._listener is None:
            return False
        if self._listener == listener:
            return True
        # Built-in bound methods, e.g. list.append, do not compare equal even if they
        # refer to the same object and function.
        listener_self = getattr(self._listener, "__self__", None)
        target_self = getattr(listener, "__self__", None)
        if listener_self is None or listener_self is not target_self:
            return False
        return (getattr(self._listener, "__name__", None)
                == getattr(listener, "__name__", None))


class BoundSignal:
    """Signal bound to a specific object instance."""

    def __init__(self, name: str, doc: Optional[str] = None):
        self.name = name
        self.__doc__ = doc
        self._connections = []
        self._tasks = set()
        self._lock = threading.RLock()

    def _remove_dead(self):
        self._connections = [connection for connection in self._connections if connection.alive()]

    def connect(self, receiver_or_listener: Any, listener: Optional[Callable] = None, *,
                weak: bool = True):
        """Connect *listener* to this signal.

        A connection can be specified either as ``connect(listener)`` or as
        ``connect(receiver, receiver.method)``. Bound receivers are referenced weakly
        by default. Pass ``weak=False`` to keep the receiver alive for the lifetime of
        the connection. Plain functions and coroutine functions are stored strongly.
        """
        if listener is None:
            target = receiver_or_listener
            if not callable(target):
                raise TypeError("Listener must be callable")
            bound_self = getattr(target, "__self__", None)
            receiver = bound_self
            func = getattr(target, "__func__", None)
        else:
            if receiver_or_listener is None:
                raise ValueError("Receiver cannot be None")
            if not callable(listener):
                raise TypeError("Listener must be callable")
            receiver = receiver_or_listener
            target = listener
            bound_self = getattr(target, "__self__", None)
            func = getattr(target, "__func__", None)
            if bound_self is not None and bound_self is not receiver:
                # The listener is attached to a different object than the explicit
                # receiver. Keep the original bound method intact.
                func = None

        connection = _Connection(receiver, target, func, weak=weak)
        with self._lock:
            self._remove_dead()
            self._connections.append(connection)

    def disconnect(self, receiver: Any = None, listener: Optional[Callable] = None):
        """Disconnect listeners from this signal and return the number removed.

        Supported forms are ``disconnect()`` to remove all connections,
        ``disconnect(listener)``, ``disconnect(receiver, listener)`` and
        ``disconnect(receiver)`` to remove all connections to a receiver.
        If *listener* is a bound method, its receiver is implied when no receiver is
        given explicitly.
        """
        any_receiver = object()
        target_receiver = any_receiver
        target_listener = listener
        target_func = None

        if listener is None:
            if receiver is None:
                target_receiver = any_receiver
                target_listener = None
            elif callable(receiver):
                target_listener = receiver
                bound_self = getattr(target_listener, "__self__", None)
                if bound_self is not None:
                    target_receiver = bound_self
                else:
                    target_receiver = any_receiver
            else:
                target_receiver = receiver
                target_listener = None
        else:
            if not callable(listener):
                raise TypeError("Listener must be callable")
            if receiver is None:
                bound_self = getattr(listener, "__self__", None)
                if bound_self is not None:
                    target_receiver = bound_self
                else:
                    target_receiver = any_receiver
            else:
                target_receiver = receiver

        if target_listener is not None:
            target_func = getattr(target_listener, "__func__", None)

        with self._lock:
            self._remove_dead()
            remaining = []
            removed = 0
            for connection in self._connections:
                matches_receiver = (target_receiver is any_receiver
                                    or connection.receiver_is(target_receiver))
                matches_listener = (target_listener is None
                                    or connection.listener_matches(target_listener, target_func))
                if matches_receiver and matches_listener:
                    removed += 1
                else:
                    remaining.append(connection)
            self._connections = remaining
            return removed

    def emit(self, *args, **kwargs):
        """Emit this signal with the given arguments."""
        with self._lock:
            self._remove_dead()
            connections = list(self._connections)

        for connection in connections:
            listener = connection.get_listener()
            if listener is None:
                continue
            try:
                result = listener(*args, **kwargs)
            except Exception:
                LOG.exception("Error in listener %r of signal '%s'", listener, self.name)
                continue
            if inspect.isawaitable(result):
                self._schedule(result, listener)

    def _schedule(self, awaitable, listener):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            if inspect.iscoroutine(awaitable):
                awaitable.close()
            LOG.error("Cannot schedule async listener %r of signal '%s': no running event loop",
                      listener, self.name)
            return

        with self._lock:
            task = asyncio.ensure_future(awaitable)
            self._tasks.add(task)
        task.add_done_callback(self._on_task_done)

    def _on_task_done(self, task):
        with self._lock:
            self._tasks.discard(task)
        if task.cancelled():
            return
        exception = task.exception()
        if exception is not None:
            LOG.error("Error in async listener of signal '%s'", self.name,
                      exc_info=(type(exception), exception, exception.__traceback__))


class Signal:
    """Descriptor implementing a lazily bound signal per instance."""

    def __init__(self, doc: Optional[str] = None):
        self.name = None
        self.__doc__ = doc

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        storage_name = f"__concert_signal_{self.name}"
        bound = instance.__dict__.get(storage_name)
        if bound is None:
            bound = BoundSignal(self.name, self.__doc__)
            instance.__dict__[storage_name] = bound
        return bound

    def __set__(self, instance, value):
        raise AttributeError(f"Signal '{self.name}' cannot be assigned")

    def __repr__(self):
        return f"<Signal {self.name}>"


def signal(func):
    """Decorator declaring a :class:`Signal` from a placeholder method."""
    return Signal(doc=inspect.getdoc(func))
