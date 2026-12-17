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


