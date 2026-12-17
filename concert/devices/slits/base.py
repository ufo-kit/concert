"""Base classes for one- and two-dimensional slit devices."""
import asyncio
from abc import ABC, abstractmethod

from concert.base import Quantity, State, check
from concert.devices.base import Device
from concert.devices.motors.base import LinearMotor
from concert.quantities import q


async def _get_motor_position(motor, center, inverted=False):
    position = await motor.get_position() - center
    return -position if inverted else position


async def _set_motor_position(motor, center, inverted, value):
    position = -value if inverted else value
    await motor.set_position(center + position)


async def _get_motor_state(*motors):
    states = await asyncio.gather(*(motor.get_state() for motor in motors))
    for state in ('moving', 'hard-limit', 'disabled'):
        if state in states:
            return state
    return 'standby'


async def _stop_motors(*motors):
    await asyncio.gather(*(motor.emergency_stop() for motor in motors))


class _SlitAxis(ABC):
    """
    Kinematics of a single slit axis with two blades: a `first` positive blade (top or right) and
    a `second` negative blade (bottom or left).

    Subclasses must implement either the blade accessors or the gap/offset accessors. The other
    pair is derived from them.
    """

    async def get_first_blade(self):
        return await self.get_gap() / 2 + await self.get_offset()

    async def set_first_blade(self, value):
        second = await self.get_second_blade()
        await asyncio.gather(
            self.set_gap(value + second),
            self.set_offset((value - second) / 2),
        )

    async def get_second_blade(self):
        return await self.get_gap() / 2 - await self.get_offset()

    async def set_second_blade(self, value):
        first = await self.get_first_blade()
        await asyncio.gather(
            self.set_gap(first + value),
            self.set_offset((first - value) / 2),
        )

    async def get_gap(self):
        return await self.get_first_blade() + await self.get_second_blade()

    async def set_gap(self, value):
        offset = await self.get_offset()
        await asyncio.gather(
            self.set_first_blade(value / 2 + offset),
            self.set_second_blade(value / 2 - offset),
        )

    async def get_offset(self):
        return (await self.get_first_blade() - await self.get_second_blade()) / 2

    async def set_offset(self, value):
        gap = await self.get_gap()
        await asyncio.gather(
            self.set_first_blade(gap / 2 + value),
            self.set_second_blade(gap / 2 - value),
        )

    @abstractmethod
    async def get_state(self):
        ...

    @abstractmethod
    async def emergency_stop(self):
        ...


class _BladeSlitAxis(_SlitAxis):
    """Single slit axis driven by two independent blade motors."""

    def __init__(self, *, motor_first, motor_second,
                 first_center=0 * q.mm, second_center=0 * q.mm,
                 first_positive_out=True, second_positive_out=True):
        self._motor_first = motor_first
        self._motor_second = motor_second
        self._first_center = first_center
        self._second_center = second_center
        self._first_positive_out = first_positive_out
        self._second_positive_out = second_positive_out
        self._motors = (motor_first, motor_second)

    async def get_first_blade(self):
        return await _get_motor_position(self._motor_first, self._first_center,
                                         not self._first_positive_out)

    async def set_first_blade(self, value):
        await _set_motor_position(self._motor_first, self._first_center,
                                  not self._first_positive_out, value)

    async def get_second_blade(self):
        return await _get_motor_position(self._motor_second, self._second_center,
                                         not self._second_positive_out)

    async def set_second_blade(self, value):
        await _set_motor_position(self._motor_second, self._second_center,
                                  not self._second_positive_out, value)

    async def get_state(self):
        return await _get_motor_state(*self._motors)

    async def emergency_stop(self):
        await _stop_motors(*self._motors)


class _GapSlitAxis(_SlitAxis):
    """Single slit axis driven by dedicated gap and offset motors."""

    def __init__(self, *, motor_gap, motor_offset,
                 gap_center=0 * q.mm, offset_center=0 * q.mm,
                 gap_inverted=False, offset_inverted=False):
        self._motor_gap = motor_gap
        self._motor_offset = motor_offset
        self._gap_center = gap_center
        self._offset_center = offset_center
        self._gap_inverted = gap_inverted
        self._offset_inverted = offset_inverted
        self._motors = (motor_gap, motor_offset)

    async def get_gap(self):
        return await _get_motor_position(self._motor_gap, self._gap_center,
                                         self._gap_inverted)

    async def set_gap(self, value):
        await _set_motor_position(self._motor_gap, self._gap_center,
                                  self._gap_inverted, value)

    async def get_offset(self):
        return await _get_motor_position(self._motor_offset, self._offset_center,
                                         self._offset_inverted)

    async def set_offset(self, value):
        await _set_motor_position(self._motor_offset, self._offset_center,
                                  self._offset_inverted, value)

    async def get_state(self):
        return await _get_motor_state(*self._motors)

    async def emergency_stop(self):
        await _stop_motors(*self._motors)


class Slit1D(Device):
    """Base class for one-dimensional slits with a single gap, offset, and state."""

    gap = Quantity(q.mm, help='Slit gap',
                   check=check(source='standby', target='standby'))
    offset = Quantity(q.mm, help='Slit offset',
                      check=check(source='standby', target='standby'))
    state = State(help='Slit state')

    async def __ainit__(self, *, axis, **kwargs):
        self._axis = axis
        await super().__ainit__(**kwargs)

    async def _get_gap(self):
        return await self._axis.get_gap()

    async def _set_gap(self, value):
        await self._axis.set_gap(value)

    async def _get_offset(self):
        return await self._axis.get_offset()

    async def _set_offset(self, value):
        await self._axis.set_offset(value)

    async def _get_state(self):
        return await self._axis.get_state()

    async def _emergency_stop(self):
        await self._axis.emergency_stop()


class VerticalSlits(Slit1D):
    """Base class for vertical one-dimensional slits with `top` and `bottom` blades."""

    top = Quantity(q.mm, help='Top slit position',
                   check=check(source='standby', target='standby'))
    bottom = Quantity(q.mm, help='Bottom slit position',
                      check=check(source='standby', target='standby'))

    async def _get_top(self):
        return await self._axis.get_first_blade()

    async def _set_top(self, value):
        await self._axis.set_first_blade(value)

    async def _get_bottom(self):
        return await self._axis.get_second_blade()

    async def _set_bottom(self, value):
        await self._axis.set_second_blade(value)


class HorizontalSlits(Slit1D):
    """Base class for horizontal one-dimensional slits with `left` and `right` blades."""

    left = Quantity(q.mm, help='Left slit position',
                    check=check(source='standby', target='standby'))
    right = Quantity(q.mm, help='Right slit position',
                     check=check(source='standby', target='standby'))

    async def _get_left(self):
        return await self._axis.get_second_blade()

    async def _set_left(self, value):
        await self._axis.set_second_blade(value)

    async def _get_right(self):
        return await self._axis.get_first_blade()

    async def _set_right(self, value):
        await self._axis.set_first_blade(value)


class BladeVerticalSlits(VerticalSlits):
    """Vertical slit driven by independent top and bottom blade motors."""

    async def __ainit__(self,
                        *,
                        motor_top: LinearMotor,
                        motor_bottom: LinearMotor,
                        top_center=0 * q.mm,
                        bottom_center=0 * q.mm,
                        top_positive_out=True,
                        bottom_positive_out=True,
                        **kwargs):
        self._motor_top = motor_top
        self._motor_bottom = motor_bottom
        self._top_center = top_center
        self._bottom_center = bottom_center
        self._top_positive_out = top_positive_out
        self._bottom_positive_out = bottom_positive_out
        axis = _BladeSlitAxis(
            motor_first=motor_top,
            motor_second=motor_bottom,
            first_center=top_center,
            second_center=bottom_center,
            first_positive_out=top_positive_out,
            second_positive_out=bottom_positive_out,
        )
        await super().__ainit__(axis=axis, **kwargs)


class BladeHorizontalSlits(HorizontalSlits):
    """Horizontal slit driven by independent left and right blade motors."""

    async def __ainit__(self,
                        *,
                        motor_left: LinearMotor,
                        motor_right: LinearMotor,
                        left_center=0 * q.mm,
                        right_center=0 * q.mm,
                        left_positive_out=True,
                        right_positive_out=True,
                        **kwargs):
        self._motor_left = motor_left
        self._motor_right = motor_right
        self._left_center = left_center
        self._right_center = right_center
        self._left_positive_out = left_positive_out
        self._right_positive_out = right_positive_out
        axis = _BladeSlitAxis(
            motor_first=motor_right,
            motor_second=motor_left,
            first_center=right_center,
            second_center=left_center,
            first_positive_out=right_positive_out,
            second_positive_out=left_positive_out,
        )
        await super().__ainit__(axis=axis, **kwargs)


class _GapSlits1DMixin:
    async def __ainit__(self,
                        *,
                        motor_gap: LinearMotor,
                        motor_offset: LinearMotor,
                        gap_center=0 * q.mm,
                        offset_center=0 * q.mm,
                        gap_inverted=False,
                        offset_inverted=False,
                        **kwargs):
        self._motor_gap = motor_gap
        self._motor_offset = motor_offset
        self._gap_center = gap_center
        self._offset_center = offset_center
        self._gap_inverted = gap_inverted
        self._offset_inverted = offset_inverted
        axis = _GapSlitAxis(
            motor_gap=motor_gap,
            motor_offset=motor_offset,
            gap_center=gap_center,
            offset_center=offset_center,
            gap_inverted=gap_inverted,
            offset_inverted=offset_inverted,
        )
        await super().__ainit__(axis=axis, **kwargs)


class GapVerticalSlits(_GapSlits1DMixin, VerticalSlits):
    """Vertical slit driven by dedicated gap and offset motors."""


class GapHorizontalSlits(_GapSlits1DMixin, HorizontalSlits):
    """Horizontal slit driven by dedicated gap and offset motors."""


class Slits(Device):
    """Base class for two-dimensional slits with independent vertical and horizontal axes."""

    top = Quantity(q.mm, help='Top slit position',
                   check=check(source='standby', target='standby', state_name='vertical_state'))
    bottom = Quantity(q.mm, help='Bottom slit position',
                      check=check(source='standby', target='standby', state_name='vertical_state'))
    left = Quantity(q.mm, help='Left slit position',
                    check=check(source='standby', target='standby', state_name='horizontal_state'))
    right = Quantity(q.mm, help='Right slit position',
                     check=check(source='standby', target='standby', state_name='horizontal_state'))
    vertical_gap = Quantity(q.mm, help='Vertical gap',
                            check=check(source='standby', target='standby',
                                        state_name='vertical_state'))
    horizontal_gap = Quantity(q.mm, help='Horizontal gap',
                              check=check(source='standby', target='standby',
                                          state_name='horizontal_state'))
    vertical_offset = Quantity(q.mm, help='Vertical offset',
                               check=check(source='standby', target='standby',
                                           state_name='vertical_state'))
    horizontal_offset = Quantity(q.mm, help='Horizontal offset',
                                 check=check(source='standby', target='standby',
                                             state_name='horizontal_state'))
    horizontal_state = State(help='Horizontal state')
    vertical_state = State(help='Vertical state')
    area = Quantity(q.mm ** 2, help='Slit area')

    async def __ainit__(self, *, vertical_axis, horizontal_axis, **kwargs):
        self._vertical_axis = vertical_axis
        self._horizontal_axis = horizontal_axis
        await super().__ainit__(**kwargs)

    async def _get_top(self):
        return await self._vertical_axis.get_first_blade()

    async def _set_top(self, value):
        await self._vertical_axis.set_first_blade(value)

    async def _get_bottom(self):
        return await self._vertical_axis.get_second_blade()

    async def _set_bottom(self, value):
        await self._vertical_axis.set_second_blade(value)

    async def _get_left(self):
        return await self._horizontal_axis.get_second_blade()

    async def _set_left(self, value):
        await self._horizontal_axis.set_second_blade(value)

    async def _get_right(self):
        return await self._horizontal_axis.get_first_blade()

    async def _set_right(self, value):
        await self._horizontal_axis.set_first_blade(value)

    async def _get_vertical_gap(self):
        return await self._vertical_axis.get_gap()

    async def _set_vertical_gap(self, value):
        await self._vertical_axis.set_gap(value)

    async def _get_horizontal_gap(self):
        return await self._horizontal_axis.get_gap()

    async def _set_horizontal_gap(self, value):
        await self._horizontal_axis.set_gap(value)

    async def _get_vertical_offset(self):
        return await self._vertical_axis.get_offset()

    async def _set_vertical_offset(self, value):
        await self._vertical_axis.set_offset(value)

    async def _get_horizontal_offset(self):
        return await self._horizontal_axis.get_offset()

    async def _set_horizontal_offset(self, value):
        await self._horizontal_axis.set_offset(value)

    async def _get_vertical_state(self):
        return await self._vertical_axis.get_state()

    async def _get_horizontal_state(self):
        return await self._horizontal_axis.get_state()

    async def _get_area(self):
        return await self._get_horizontal_gap() * await self._get_vertical_gap()

    async def _emergency_stop(self):
        await asyncio.gather(
            self._vertical_axis.emergency_stop(),
            self._horizontal_axis.emergency_stop(),
        )


class BladeSlits(Slits):
    """
    Slit that is composed of four blades. The blades can be moved independently.
    Offsets and openings (gaps) are calculated from the blade positions.
    """

    async def __ainit__(self,
                        *,
                        motor_top: LinearMotor,
                        motor_bottom: LinearMotor,
                        motor_left: LinearMotor,
                        motor_right: LinearMotor,
                        top_center=0 * q.mm,
                        bottom_center=0 * q.mm,
                        left_center=0 * q.mm,
                        right_center=0 * q.mm,
                        top_positive_out=True,
                        bottom_positive_out=True,
                        left_positive_out=True,
                        right_positive_out=True,
                        **kwargs):
        """
        Initialize the BladeSlits.

        :param motor_top: Motor for the top blade.
        :param motor_bottom: Motor for the bottom blade.
        :param motor_left: Motor for the left blade.
        :param motor_right: Motor for the right blade.
        :param top_center: Motor position where the top blade is centered on the beam.
        :param bottom_center: Motor position where the bottom blade is centered on the beam.
        :param left_center: Motor position where the left blade is centered on the beam.
        :param right_center: Motor position where the right blade is centered on the beam.
        :param top_positive_out: True if the top blade moves outwards for positive motor positions.
        :param bottom_positive_out: True if the bottom blade moves outwards for positive motor
            positions.
        :param left_positive_out: True if the left blade moves outwards for positive motor
            positions.
        :param right_positive_out: True if the right blade moves outwards for positive motor
            positions.
        """
        self._motor_top = motor_top
        self._motor_bottom = motor_bottom
        self._motor_left = motor_left
        self._motor_right = motor_right
        self._top_center = top_center
        self._bottom_center = bottom_center
        self._left_center = left_center
        self._right_center = right_center
        self._top_positive_out = top_positive_out
        self._bottom_positive_out = bottom_positive_out
        self._left_positive_out = left_positive_out
        self._right_positive_out = right_positive_out
        vertical_axis = _BladeSlitAxis(
            motor_first=motor_top,
            motor_second=motor_bottom,
            first_center=top_center,
            second_center=bottom_center,
            first_positive_out=top_positive_out,
            second_positive_out=bottom_positive_out,
        )
        horizontal_axis = _BladeSlitAxis(
            motor_first=motor_right,
            motor_second=motor_left,
            first_center=right_center,
            second_center=left_center,
            first_positive_out=right_positive_out,
            second_positive_out=left_positive_out,
        )
        await super().__ainit__(vertical_axis=vertical_axis,
                                horizontal_axis=horizontal_axis, **kwargs)


class GapSlits(Slits):
    """
    Slit composed of two blade pairs whose gap and offset are each driven by a dedicated physical
    motor. Blade positions are derived from the gap and offset motor positions. Moving a blade
    changes the gap by the full movement and the offset by half of the movement so that the
    opposing blade stays in place.
    """

    async def __ainit__(self,
                        *,
                        motor_vertical_gap: LinearMotor,
                        motor_vertical_offset: LinearMotor,
                        motor_horizontal_gap: LinearMotor,
                        motor_horizontal_offset: LinearMotor,
                        vertical_gap_center=0 * q.mm,
                        vertical_offset_center=0 * q.mm,
                        horizontal_gap_center=0 * q.mm,
                        horizontal_offset_center=0 * q.mm,
                        vertical_gap_inverted=False,
                        vertical_offset_inverted=False,
                        horizontal_gap_inverted=False,
                        horizontal_offset_inverted=False,
                        **kwargs):
        """
        Initialize the GapSlits.

        :param motor_vertical_gap: Motor controlling the vertical gap.
        :param motor_vertical_offset: Motor controlling the vertical offset.
        :param motor_horizontal_gap: Motor controlling the horizontal gap.
        :param motor_horizontal_offset: Motor controlling the horizontal offset.
        :param vertical_gap_center: Motor position corresponding to a zero vertical gap.
        :param vertical_offset_center: Motor position corresponding to a zero vertical offset.
        :param horizontal_gap_center: Motor position corresponding to a zero horizontal gap.
        :param horizontal_offset_center: Motor position corresponding to a zero horizontal offset.
        :param vertical_gap_inverted: True if a negative motor position increases the vertical
            gap.
        :param vertical_offset_inverted: True if a negative motor position increases the vertical
            offset.
        :param horizontal_gap_inverted: True if a negative motor position increases the horizontal
            gap.
        :param horizontal_offset_inverted: True if a negative motor position increases the
            horizontal offset.
        """
        self._motor_vertical_gap = motor_vertical_gap
        self._motor_vertical_offset = motor_vertical_offset
        self._motor_horizontal_gap = motor_horizontal_gap
        self._motor_horizontal_offset = motor_horizontal_offset
        self._vertical_gap_center = vertical_gap_center
        self._vertical_offset_center = vertical_offset_center
        self._horizontal_gap_center = horizontal_gap_center
        self._horizontal_offset_center = horizontal_offset_center
        self._vertical_gap_inverted = vertical_gap_inverted
        self._vertical_offset_inverted = vertical_offset_inverted
        self._horizontal_gap_inverted = horizontal_gap_inverted
        self._horizontal_offset_inverted = horizontal_offset_inverted
        vertical_axis = _GapSlitAxis(
            motor_gap=motor_vertical_gap,
            motor_offset=motor_vertical_offset,
            gap_center=vertical_gap_center,
            offset_center=vertical_offset_center,
            gap_inverted=vertical_gap_inverted,
            offset_inverted=vertical_offset_inverted,
        )
        horizontal_axis = _GapSlitAxis(
            motor_gap=motor_horizontal_gap,
            motor_offset=motor_horizontal_offset,
            gap_center=horizontal_gap_center,
            offset_center=horizontal_offset_center,
            gap_inverted=horizontal_gap_inverted,
            offset_inverted=horizontal_offset_inverted,
        )
        await super().__ainit__(vertical_axis=vertical_axis,
                                horizontal_axis=horizontal_axis, **kwargs)
