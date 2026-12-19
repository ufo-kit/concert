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
parameters under the ``runnable`` key.

Parameters from a metadata snapshot can be restored with
:meth:`~concert.runnable.ManagedRunnable.load_parameters`. Existing writable
parameters of the runnable and of devices registered with
:meth:`~concert.runnable.ManagedRunnable.add_device_to_log` are restored, while
read-only parameters such as ``state`` or ``current_name`` are skipped. Values
are converted back to their parameter types, including units for quantities.

.. warning::

    All logged device parameters are restored unless excluded. This can trigger
    physical actions, for example moving a motor when its ``position`` parameter
    is restored.

Parameters can be excluded from restoring with the ``exclude_from_restore``
list or for a single call with the ``exclude`` argument. The list can be defined
on a runnable or device class and changed on a single instance at runtime;
every instance gets its own list. For example,
``motor.exclude_from_restore = ['position']`` or
``motor.exclude_from_restore.append('position')`` prevents that motor from
being moved during restoration without affecting other motors of the same
class. Device parameters passed to ``exclude`` are addressed as
``device_name.parameter_name``.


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
