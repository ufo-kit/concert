"""Dummy slit devices."""
from concert.devices.motors.dummy import LinearMotor
from concert.devices.slits import base
from concert.quantities import q


class BladeSlits(base.BladeSlits):
    """Slit composed of four dummy linear motors."""

    async def __ainit__(self, **kwargs):
        await super().__ainit__(motor_top=await LinearMotor(position=1 * q.mm),
                                motor_bottom=await LinearMotor(position=1 * q.mm),
                                motor_left=await LinearMotor(position=1 * q.mm),
                                motor_right=await LinearMotor(position=1 * q.mm),
                                **kwargs)


class GapSlits(base.GapSlits):
    """Slit composed of four dummy linear motors controlling gaps and offsets."""

    async def __ainit__(self, **kwargs):
        await super().__ainit__(motor_vertical_gap=await LinearMotor(position=2 * q.mm),
                                motor_vertical_offset=await LinearMotor(position=0 * q.mm),
                                motor_horizontal_gap=await LinearMotor(position=2 * q.mm),
                                motor_horizontal_offset=await LinearMotor(position=0 * q.mm),
                                **kwargs)


class BladeVerticalSlits(base.BladeVerticalSlits):
    """Vertical slit composed of two dummy linear blade motors."""

    async def __ainit__(self, **kwargs):
        await super().__ainit__(motor_top=await LinearMotor(position=1 * q.mm),
                                motor_bottom=await LinearMotor(position=1 * q.mm),
                                **kwargs)


class BladeHorizontalSlits(base.BladeHorizontalSlits):
    """Horizontal slit composed of two dummy linear blade motors."""

    async def __ainit__(self, **kwargs):
        await super().__ainit__(motor_left=await LinearMotor(position=1 * q.mm),
                                motor_right=await LinearMotor(position=1 * q.mm),
                                **kwargs)


class GapVerticalSlits(base.GapVerticalSlits):
    """Vertical slit composed of dummy gap and offset motors."""

    async def __ainit__(self, **kwargs):
        await super().__ainit__(motor_gap=await LinearMotor(position=2 * q.mm),
                                motor_offset=await LinearMotor(position=0 * q.mm),
                                **kwargs)


class GapHorizontalSlits(base.GapHorizontalSlits):
    """Horizontal slit composed of dummy gap and offset motors."""

    async def __ainit__(self, **kwargs):
        await super().__ainit__(motor_gap=await LinearMotor(position=2 * q.mm),
                                motor_offset=await LinearMotor(position=0 * q.mm),
                                **kwargs)
