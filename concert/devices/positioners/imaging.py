"""Imaging positioner which can also move in units of detector pixels."""
from concert.devices.positioners import base
from concert.quantities import q


class Positioner(base.Positioner):
    """A positioner which takes into account a detector with some pixel size.

    The ``x`` and ``y`` DOFs can be given in detector pixels as well as in
    length units for both absolute and relative movements.  Pixel values are
    converted using the detector's pixel width/height.  Pixel values for other
    DOFs are rejected unless the value is zero.
    """

    async def __ainit__(self, *, detector, **kwargs):
        await super().__ainit__(**kwargs)
        self.detector = detector

    @staticmethod
    def _is_pixel(value):
        """Return whether *value* is a quantity expressed in pixels."""
        return hasattr(value, 'units') and value.units == q.pixel

    async def _convert_input_value(self, dof, value):
        """Convert pixel values for x/y to physical units using the detector."""
        if not self._is_pixel(value):
            return value

        parameter = self[dof]
        if value.magnitude == 0:
            return 0 * parameter.unit

        if dof == 'x':
            pixel_size = (await self.detector.get_pixel_width()).to(parameter.unit)
        elif dof == 'y':
            pixel_size = (await self.detector.get_pixel_height()).to(parameter.unit)
        else:
            raise base.PositionerError(
                f"Cannot set '{dof}' coordinate position in pixels."
            )

        return value.magnitude * pixel_size
