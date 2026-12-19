Core objects
============

Parameters
----------

.. autoclass:: concert.base.Parameter
    :members:

.. autoclass:: concert.base.ParameterValue
    :members:

.. autoclass:: concert.base.Quantity
    :show-inheritance:
    :members:

.. autoclass:: concert.base.QuantityValue
    :show-inheritance:
    :members:


Collection of parameters
------------------------

.. autoclass:: concert.base.Parameterizable
    :members:

.. autoclass:: concert.base.RunnableParameterizable
    :members:

Managed execution
-----------------

.. autoclass:: concert.runnable.ManagedRunnable
    :show-inheritance:
    :members:

Managed run storage uses ``separate_runs`` and defaults to directories named
``run_0000``, ``run_0001``, and so on. Metadata snapshots store the runnable's
parameters under the ``runnable`` key. Devices registered with
:meth:`~concert.runnable.ManagedRunnable.add_device_to_log` are stored under
their registration name and can be unregistered with
:meth:`~concert.runnable.ManagedRunnable.remove_device_from_log`.


State machine
-------------

.. autoclass:: concert.base.State
    :members:

.. autofunction:: concert.base.check

.. autofunction:: concert.base.transition


Devices
-------

.. autoclass:: concert.devices.base.Device
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.dummy.DeviceWithClassGetter

.. autoclass:: concert.devices.dummy.DeviceWithSetterInConstructor
Asynchronous execution
----------------------

.. automodule:: concert.coroutines.base
    :members:


Exceptions
----------

.. autoclass:: concert.base.UnitError
.. autoclass:: concert.base.LimitError
.. autoclass:: concert.base.ParameterError
.. autoclass:: concert.base.AccessorNotImplementedError
.. autoclass:: concert.base.ReadAccessError
.. autoclass:: concert.base.WriteAccessError
.. autoclass:: concert.base.StateError


Configuration
-------------

.. automodule:: concert.config
    :members:


Sessions
========

.. automodule:: concert.session.utils
    :members:


Networking
==========

Networking package facilitates all network connections, e.g. sockets and Tango.


Socket Connections
------------------

.. autoclass:: concert.networking.base.SocketConnection
    :members:


TANGO
-----

.. _Tango: http://www.tango-controls.org/
.. _PyTango: http://www.esrf.eu/computing/cs/tango/tango_doc/kernel_doc/pytango/latest/index.html
.. _DeviceProxy: http://www.esrf.eu/computing/cs/tango/tango_doc/kernel_doc/pytango/latest/client_api/device_proxy.html

Tango_ devices are interfaced by PyTango_, one can obtain the DeviceProxy_ by
the :py:func:`get_tango_device` function.

.. autofunction:: concert.networking.base.get_tango_device


Helpers
=======

.. automodule:: concert.helpers
    :members:


Storage
=======

.. automodule:: concert.storage
    :members:
