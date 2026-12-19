"""Dummy positioners."""
from concert.devices.detectors.dummy import Detector
from concert.devices.positioners import base
from concert.devices.positioners.imaging import Positioner as ImagingBasePositioner
from concert.quantities import q


class Positioner(base.Positioner):
    """An in-memory dummy positioner with an arbitrary set of DOFs.

    By default it provides the six common hexapod DOFs.  Pass ``dofs=...`` to
    the constructor to use a different set, for example::

        positioner = await Positioner(dofs={'u': q.mm, 'theta': q.deg})
    """

    dofs = {
        'x': q.mm,
        'y': q.mm,
        'z': q.mm,
        'rx': q.deg,
        'ry': q.deg,
        'rz': q.deg,
    }

    async def __ainit__(self, *, dofs=None, positions=None, **kwargs):
        await super().__ainit__(dofs=dofs, **kwargs)
        self._positions = {
            name: 0 * spec.unit for name, spec in self._dof_specs.items()
        }
        self._targets = dict(self._positions)

        if positions:
            await self._move_to_position(positions, relative=False)

    async def _get_dof_position(self, dof):
        return self._positions[dof]

    async def _get_dof_target(self, dof):
        return self._targets[dof]

    async def _write_target(self, dof, value):
        self._targets[dof] = value

    async def _move_to_target(self):
        self._positions = dict(self._targets)


class ImagingPositioner(Positioner, ImagingBasePositioner):
    """A dummy imaging positioner."""

    async def __ainit__(self, *, detector=None, dofs=None, positions=None, **kwargs):
        if detector is None:
            detector = await Detector()
        await super().__ainit__(
            detector=detector, dofs=dofs, positions=positions, **kwargs
        )
