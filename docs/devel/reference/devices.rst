Device classes
==============

Cameras
-------

.. automodule:: concert.devices.cameras.base
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.cameras.uca.Camera

.. autoclass:: concert.devices.cameras.dummy.Camera


Grippers
--------

.. automodule:: concert.devices.grippers.base
    :show-inheritance:
    :members:


I/O
---

.. autoclass:: concert.devices.io.base.Signal
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.io.base.IO
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.io.dummy.IO


Lightsources
--------------

.. autoclass:: concert.devices.lightsources.base.LightSource
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.lightsources.dummy.LightSource


Monochromators
--------------

.. autoclass:: concert.devices.monochromators.base.Monochromator
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.monochromators.doublemonochromator.Monochromator
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.monochromators.dummy.Monochromator

.. autoclass:: concert.devices.monochromators.dummy.DoubleMonochromator


Motors
------

Linear
~~~~~~

Linear motors are characterized by moving along a straight line.

.. autoclass:: concert.devices.motors.base.LinearMotor
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.motors.base.ContinuousLinearMotor
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.motors.dummy.LinearMotor
.. autoclass:: concert.devices.motors.dummy.ContinuousLinearMotor

Rotational
~~~~~~~~~~

Rotational motors are characterized by rotating around an axis.

.. autoclass:: concert.devices.motors.base.RotationMotor
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.motors.base.ContinuousRotationMotor
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.motors.dummy.RotationMotor
.. autoclass:: concert.devices.motors.dummy.ContinuousRotationMotor


Photodiodes
-----------

Photodiodes measure light intensity.

.. autoclass:: concert.devices.photodiodes.base.PhotoDiode
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.photodiodes.dummy.PhotoDiode


Positioners
-----------

Positioner is an abstract base class for devices with an arbitrary set of
degrees of freedom (DOFs), including devices with parallel kinematics such as
hexapods.  Subclasses define their DOFs and implement the low-level movement
hooks; absolute and relative movement of any subset of DOFs is handled by the
base class.

A single DOF can also be accessed as a temporary ``LinearMotor`` or
``RotationMotor`` through :meth:`concert.devices.positioners.base.Positioner.get_dof_motor`.
With the default ``lock=True`` this reserves the positioner for that DOF and
blocks movement of other DOFs until :meth:`~concert.devices.positioners.base.Positioner.release_dof_motor`
is called.  The :meth:`~concert.devices.positioners.base.Positioner.dof_motor_context`
context manager performs the lock/release cycle automatically.

.. autoclass:: concert.devices.positioners.base.Positioner
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.positioners.dummy.Positioner

Motor Positioners
~~~~~~~~~~~~~~~~~

A :class:`concert.devices.positioners.motor.MotorPositioner` builds a DOF-based
positioner from individual linear and rotation motors.  All DOFs move in
parallel.  Before any motor starts moving, every target is checked against the
DOF limits and the underlying motor's position limits.  If a movement fails,
the motors are stopped and, depending on ``on_failure``, either rolled back to
their previous measured positions or left stopped.  Its ``state`` is a combined
state derived from all underlying motors.

.. autoclass:: concert.devices.positioners.motor.MotorPositioner
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.positioners.motor.MotorDof


Imaging Positioners
~~~~~~~~~~~~~~~~~~~

Imaging positioner is a positioner capable of moving in *x* and *y*
directions by the given amount of pixels.

.. autoclass:: concert.devices.positioners.imaging.Positioner
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.positioners.dummy.ImagingPositioner


Pumps
-----

.. autoclass:: concert.devices.pumps.base.Pump
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.pumps.dummy.Pump


Sample changers
---------------

.. autoclass:: concert.devices.samplechangers.base.SampleChanger
    :show-inheritance:
    :members:


Scales
------

.. autoclass:: concert.devices.scales.base.Scales
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.scales.base.TarableScales
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.scales.dummy.Scales


Shutters
--------

.. autoclass:: concert.devices.shutters.base.Shutter
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.shutters.dummy.Shutter


Storage rings
-------------

.. autoclass:: concert.devices.storagerings.base.StorageRing
    :show-inheritance:
    :members:

.. autoclass:: concert.devices.storagerings.dummy.StorageRing


X-ray tubes
-----------

.. autoclass:: concert.devices.xraytubes.base.XRayTube
    :show-inheritance:
    :members:
