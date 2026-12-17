from concert.base import TransitionNotAllowed
from concert.coroutines.base import wait_until
from concert.devices.motors.dummy import LinearMotor
from concert.devices.slits.base import BladeSlits as BaseBladeSlits
from concert.devices.slits.base import GapSlits as BaseGapSlits
from concert.devices.slits.dummy import (BladeHorizontalSlits, BladeSlits, BladeVerticalSlits,
                                         GapHorizontalSlits, GapSlits, GapVerticalSlits)
from concert.tests import TestCase
from concert.quantities import q


async def wait_for_state(device, state_name, expected_state, timeout=1 * q.s):
    async def condition():
        return await device[state_name].get() == expected_state

    await wait_until(condition, sleep_time=0.001 * q.s, timeout=timeout)


class TestBladeSlits(TestCase):

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.slits = await BladeSlits()

    async def test_blades(self):
        await self.slits.set_top(2 * q.mm)
        self.assertEqual(2 * q.mm, await self.slits.get_top())

        await self.slits.set_top(2 * q.mm)
        self.assertEqual(2 * q.mm, await self.slits.get_top())

        await self.slits.set_bottom(2 * q.mm)
        self.assertEqual(2 * q.mm, await self.slits.get_bottom())

        await self.slits.set_left(2 * q.mm)
        self.assertEqual(2 * q.mm, await self.slits.get_left())

        await self.slits.set_right(2 * q.mm)
        self.assertEqual(2 * q.mm, await self.slits.get_right())

    async def test_vertical_gap_offsets(self):
        await self.slits.set_top(2 * q.mm)
        await self.slits.set_bottom(2 * q.mm)
        self.assertEqual(0 * q.mm, await self.slits.get_vertical_offset())
        self.assertEqual(4 * q.mm, await self.slits.get_vertical_gap())

        await self.slits.set_top(2 * q.mm)
        await self.slits.set_bottom(0 * q.mm)
        self.assertEqual(1 * q.mm, await self.slits.get_vertical_offset())
        self.assertEqual(2 * q.mm, await self.slits.get_vertical_gap())

    async def test_vertical_gap_offset_setters(self):
        await self.slits.set_top(1 * q.mm)
        await self.slits.set_bottom(1 * q.mm)

        await self.slits.set_vertical_offset(1 * q.mm)
        self.assertEqual(2 * q.mm, await self.slits.get_vertical_gap())
        self.assertEqual(1 * q.mm, await self.slits.get_vertical_offset())
        self.assertEqual(2 * q.mm, await self.slits.get_top())
        self.assertEqual(0 * q.mm, await self.slits.get_bottom())

        await self.slits.set_vertical_gap(4 * q.mm)
        self.assertEqual(4 * q.mm, await self.slits.get_vertical_gap())
        self.assertEqual(1 * q.mm, await self.slits.get_vertical_offset())
        self.assertEqual(3 * q.mm, await self.slits.get_top())
        self.assertEqual(1 * q.mm, await self.slits.get_bottom())

    async def test_horizontal_gap_offsets(self):
        await self.slits.set_left(2 * q.mm)
        await self.slits.set_right(2 * q.mm)
        self.assertEqual(0 * q.mm, await self.slits.get_horizontal_offset())
        self.assertEqual(4 * q.mm, await self.slits.get_horizontal_gap())

        await self.slits.set_left(2 * q.mm)
        await self.slits.set_right(0 * q.mm)
        self.assertEqual(-1 * q.mm, await self.slits.get_horizontal_offset())
        self.assertEqual(2 * q.mm, await self.slits.get_horizontal_gap())

    async def test_horizontal_gap_offset_setters(self):
        await self.slits.set_left(1 * q.mm)
        await self.slits.set_right(1 * q.mm)

        await self.slits.set_horizontal_offset(1 * q.mm)
        self.assertEqual(2 * q.mm, await self.slits.get_horizontal_gap())
        self.assertEqual(1 * q.mm, await self.slits.get_horizontal_offset())
        self.assertEqual(0 * q.mm, await self.slits.get_left())
        self.assertEqual(2 * q.mm, await self.slits.get_right())

        await self.slits.set_horizontal_gap(4 * q.mm)
        self.assertEqual(4 * q.mm, await self.slits.get_horizontal_gap())
        self.assertEqual(1 * q.mm, await self.slits.get_horizontal_offset())
        self.assertEqual(1 * q.mm, await self.slits.get_left())
        self.assertEqual(3 * q.mm, await self.slits.get_right())

    async def test_area(self):
        await self.slits.set_vertical_gap(4 * q.mm)
        await self.slits.set_horizontal_gap(2 * q.mm)
        self.assertEqual(8 * q.mm ** 2, await self.slits.get_area())

    async def test_states(self):
        await self.slits.set_top(0 * q.mm)
        await self.slits.set_bottom(0 * q.mm)
        await self.slits.set_left(0 * q.mm)
        await self.slits.set_right(0 * q.mm)

        await self.slits._motor_top.set_motion_velocity(1 * q.mm / q.s)
        await self.slits._motor_bottom.set_motion_velocity(1 * q.mm / q.s)
        await self.slits._motor_left.set_motion_velocity(1 * q.mm / q.s)
        await self.slits._motor_right.set_motion_velocity(1 * q.mm / q.s)

        self.assertEqual('standby', await self.slits.get_vertical_state())
        self.assertEqual('standby', await self.slits.get_horizontal_state())

        f = self.slits.set_top(0.1 * q.mm)
        await wait_for_state(self.slits, 'vertical_state', 'moving')
        self.assertEqual('moving', await self.slits.get_vertical_state())
        self.assertEqual('standby', await self.slits.get_horizontal_state())
        await f

        f = self.slits.set_bottom(0.1 * q.mm)
        await wait_for_state(self.slits, 'vertical_state', 'moving')
        self.assertEqual('moving', await self.slits.get_vertical_state())
        self.assertEqual('standby', await self.slits.get_horizontal_state())
        await f

        f = self.slits.set_left(0.1 * q.mm)
        await wait_for_state(self.slits, 'horizontal_state', 'moving')
        self.assertEqual('moving', await self.slits.get_horizontal_state())
        self.assertEqual('standby', await self.slits.get_vertical_state())
        await f

        f = self.slits.set_right(0.1 * q.mm)
        await wait_for_state(self.slits, 'horizontal_state', 'moving')
        self.assertEqual('moving', await self.slits.get_horizontal_state())
        self.assertEqual('standby', await self.slits.get_vertical_state())
        await f


class TestBladeSlitsCalibration(TestCase):

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.slits = await BaseBladeSlits(
            motor_top=await LinearMotor(position=0 * q.mm),
            motor_bottom=await LinearMotor(position=0 * q.mm),
            motor_left=await LinearMotor(position=0 * q.mm),
            motor_right=await LinearMotor(position=0 * q.mm),
            top_center=1 * q.mm,
            bottom_center=-1 * q.mm,
            left_center=0 * q.mm,
            right_center=2 * q.mm,
            top_positive_out=False,
            bottom_positive_out=True,
            left_positive_out=False,
            right_positive_out=True,
        )

    async def test_centers_and_directions(self):
        self.assertEqual(1 * q.mm, await self.slits.get_top())
        self.assertEqual(1 * q.mm, await self.slits.get_bottom())
        self.assertEqual(0 * q.mm, await self.slits.get_left())
        self.assertEqual(-2 * q.mm, await self.slits.get_right())
        self.assertEqual(2 * q.mm, await self.slits.get_vertical_gap())
        self.assertEqual(0 * q.mm, await self.slits.get_vertical_offset())

        await self.slits.set_top(2 * q.mm)
        await self.slits.set_bottom(2 * q.mm)
        await self.slits.set_left(2 * q.mm)
        await self.slits.set_right(2 * q.mm)

        self.assertEqual(2 * q.mm, await self.slits.get_top())
        self.assertEqual(2 * q.mm, await self.slits.get_bottom())
        self.assertEqual(2 * q.mm, await self.slits.get_left())
        self.assertEqual(2 * q.mm, await self.slits.get_right())
        self.assertEqual(4 * q.mm, await self.slits.get_vertical_gap())
        self.assertEqual(4 * q.mm, await self.slits.get_horizontal_gap())
        self.assertEqual(0 * q.mm, await self.slits.get_vertical_offset())
        self.assertEqual(0 * q.mm, await self.slits.get_horizontal_offset())

        await self.slits.set_horizontal_gap(2 * q.mm)
        self.assertEqual(2 * q.mm, await self.slits.get_horizontal_gap())
        self.assertEqual(1 * q.mm, await self.slits.get_left())
        self.assertEqual(1 * q.mm, await self.slits.get_right())

    async def test_hard_limit_state(self):
        slits = await BaseBladeSlits(
            motor_top=await LinearMotor(position=1 * q.mm, upper_hard_limit=0 * q.mm),
            motor_bottom=await LinearMotor(position=1 * q.mm),
            motor_left=await LinearMotor(position=1 * q.mm),
            motor_right=await LinearMotor(position=1 * q.mm),
        )

        self.assertEqual('hard-limit', await slits.get_vertical_state())
        self.assertEqual('standby', await slits.get_horizontal_state())
        with self.assertRaises(TransitionNotAllowed):
            await slits.set_top(0 * q.mm)


class TestGapSlits(TestCase):

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.slits = await GapSlits()

    async def test_initial_geometry(self):
        self.assertEqual(2 * q.mm, await self.slits.get_vertical_gap())
        self.assertEqual(0 * q.mm, await self.slits.get_vertical_offset())
        self.assertEqual(2 * q.mm, await self.slits.get_horizontal_gap())
        self.assertEqual(0 * q.mm, await self.slits.get_horizontal_offset())
        self.assertEqual(1 * q.mm, await self.slits.get_top())
        self.assertEqual(1 * q.mm, await self.slits.get_bottom())
        self.assertEqual(1 * q.mm, await self.slits.get_left())
        self.assertEqual(1 * q.mm, await self.slits.get_right())
        self.assertEqual(4 * q.mm ** 2, await self.slits.get_area())

    async def test_gap_and_offset_motors(self):
        await self.slits.set_vertical_gap(4 * q.mm)
        self.assertEqual(4 * q.mm, await self.slits._motor_vertical_gap.get_position())
        self.assertEqual(2 * q.mm, await self.slits.get_top())
        self.assertEqual(2 * q.mm, await self.slits.get_bottom())

        await self.slits.set_vertical_offset(1 * q.mm)
        self.assertEqual(1 * q.mm, await self.slits._motor_vertical_offset.get_position())
        self.assertEqual(3 * q.mm, await self.slits.get_top())
        self.assertEqual(1 * q.mm, await self.slits.get_bottom())

        await self.slits.set_top(2 * q.mm)
        self.assertEqual(3 * q.mm, await self.slits._motor_vertical_gap.get_position())
        self.assertEqual(0.5 * q.mm, await self.slits._motor_vertical_offset.get_position())
        self.assertEqual(2 * q.mm, await self.slits.get_top())
        self.assertEqual(1 * q.mm, await self.slits.get_bottom())
        self.assertEqual(3 * q.mm, await self.slits.get_vertical_gap())
        self.assertEqual(0.5 * q.mm, await self.slits.get_vertical_offset())

        await self.slits.set_bottom(0 * q.mm)
        self.assertEqual(2 * q.mm, await self.slits._motor_vertical_gap.get_position())
        self.assertEqual(1 * q.mm, await self.slits._motor_vertical_offset.get_position())
        self.assertEqual(2 * q.mm, await self.slits.get_top())
        self.assertEqual(0 * q.mm, await self.slits.get_bottom())

        await self.slits.set_horizontal_gap(4 * q.mm)
        await self.slits.set_horizontal_offset(-1 * q.mm)
        self.assertEqual(3 * q.mm, await self.slits.get_left())
        self.assertEqual(1 * q.mm, await self.slits.get_right())
        self.assertEqual(-1 * q.mm, await self.slits.get_horizontal_offset())

        await self.slits.set_right(0 * q.mm)
        self.assertEqual(3 * q.mm, await self.slits.get_left())
        self.assertEqual(0 * q.mm, await self.slits.get_right())
        self.assertEqual(3 * q.mm, await self.slits.get_horizontal_gap())
        self.assertEqual(-1.5 * q.mm, await self.slits.get_horizontal_offset())

        await self.slits.set_left(1 * q.mm)
        self.assertEqual(1 * q.mm, await self.slits.get_left())
        self.assertEqual(0 * q.mm, await self.slits.get_right())
        self.assertEqual(1 * q.mm, await self.slits.get_horizontal_gap())
        self.assertEqual(-0.5 * q.mm, await self.slits.get_horizontal_offset())

    async def test_states(self):
        await self.slits.set_vertical_gap(0 * q.mm)
        await self.slits._motor_vertical_gap.set_motion_velocity(1 * q.mm / q.s)
        await self.slits._motor_vertical_offset.set_motion_velocity(1 * q.mm / q.s)
        await self.slits._motor_horizontal_gap.set_motion_velocity(1 * q.mm / q.s)
        await self.slits._motor_horizontal_offset.set_motion_velocity(1 * q.mm / q.s)

        self.assertEqual('standby', await self.slits.get_vertical_state())
        self.assertEqual('standby', await self.slits.get_horizontal_state())

        f = self.slits.set_vertical_gap(0.1 * q.mm)
        await wait_for_state(self.slits, 'vertical_state', 'moving')
        self.assertEqual('moving', await self.slits.get_vertical_state())
        self.assertEqual('standby', await self.slits.get_horizontal_state())
        await f

        f = self.slits.set_horizontal_offset(0.1 * q.mm)
        await wait_for_state(self.slits, 'horizontal_state', 'moving')
        self.assertEqual('moving', await self.slits.get_horizontal_state())
        self.assertEqual('standby', await self.slits.get_vertical_state())
        await f


class TestGapSlitsCalibration(TestCase):

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.slits = await BaseGapSlits(
            motor_vertical_gap=await LinearMotor(position=-2 * q.mm),
            motor_vertical_offset=await LinearMotor(position=1 * q.mm),
            motor_horizontal_gap=await LinearMotor(position=4 * q.mm),
            motor_horizontal_offset=await LinearMotor(position=-1 * q.mm),
            vertical_gap_center=0 * q.mm,
            vertical_offset_center=1 * q.mm,
            horizontal_gap_center=2 * q.mm,
            horizontal_offset_center=0 * q.mm,
            vertical_gap_inverted=True,
            vertical_offset_inverted=False,
            horizontal_gap_inverted=False,
            horizontal_offset_inverted=True,
        )

    async def test_centers_and_directions(self):
        self.assertEqual(2 * q.mm, await self.slits.get_vertical_gap())
        self.assertEqual(0 * q.mm, await self.slits.get_vertical_offset())
        self.assertEqual(2 * q.mm, await self.slits.get_horizontal_gap())
        self.assertEqual(1 * q.mm, await self.slits.get_horizontal_offset())
        self.assertEqual(0 * q.mm, await self.slits.get_left())
        self.assertEqual(2 * q.mm, await self.slits.get_right())

        await self.slits.set_vertical_gap(4 * q.mm)
        await self.slits.set_horizontal_offset(0 * q.mm)
        self.assertEqual(-4 * q.mm, await self.slits._motor_vertical_gap.get_position())
        self.assertEqual(0 * q.mm, await self.slits._motor_horizontal_offset.get_position())
        self.assertEqual(4 * q.mm, await self.slits.get_vertical_gap())
        self.assertEqual(0 * q.mm, await self.slits.get_horizontal_offset())


class TestBladeVerticalSlits(TestCase):

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.slits = await BladeVerticalSlits()

    async def test_blades_gap_offset(self):
        self.assertEqual(1 * q.mm, await self.slits.get_top())
        self.assertEqual(1 * q.mm, await self.slits.get_bottom())
        self.assertEqual(2 * q.mm, await self.slits.get_gap())
        self.assertEqual(0 * q.mm, await self.slits.get_offset())

        await self.slits.set_top(2 * q.mm)
        self.assertEqual(2 * q.mm, await self.slits.get_top())
        self.assertEqual(1 * q.mm, await self.slits.get_bottom())
        self.assertEqual(3 * q.mm, await self.slits.get_gap())
        self.assertEqual(0.5 * q.mm, await self.slits.get_offset())

        await self.slits.set_gap(4 * q.mm)
        self.assertEqual(4 * q.mm, await self.slits.get_gap())
        self.assertEqual(0.5 * q.mm, await self.slits.get_offset())

        await self.slits.set_offset(1 * q.mm)
        self.assertEqual(3 * q.mm, await self.slits.get_top())
        self.assertEqual(1 * q.mm, await self.slits.get_bottom())

    async def test_state(self):
        await self.slits.set_top(0 * q.mm)
        await self.slits._motor_top.set_motion_velocity(1 * q.mm / q.s)
        await self.slits._motor_bottom.set_motion_velocity(1 * q.mm / q.s)

        f = self.slits.set_top(0.1 * q.mm)
        await wait_for_state(self.slits, 'state', 'moving')
        self.assertEqual('moving', await self.slits.get_state())
        await f
        self.assertEqual('standby', await self.slits.get_state())


class TestBladeHorizontalSlits(TestCase):

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.slits = await BladeHorizontalSlits()

    async def test_blades_gap_offset(self):
        self.assertEqual(1 * q.mm, await self.slits.get_left())
        self.assertEqual(1 * q.mm, await self.slits.get_right())
        self.assertEqual(2 * q.mm, await self.slits.get_gap())
        self.assertEqual(0 * q.mm, await self.slits.get_offset())

        await self.slits.set_left(2 * q.mm)
        self.assertEqual(2 * q.mm, await self.slits.get_left())
        self.assertEqual(1 * q.mm, await self.slits.get_right())
        self.assertEqual(3 * q.mm, await self.slits.get_gap())
        self.assertEqual(-0.5 * q.mm, await self.slits.get_offset())

        await self.slits.set_gap(4 * q.mm)
        self.assertEqual(4 * q.mm, await self.slits.get_gap())
        self.assertEqual(-0.5 * q.mm, await self.slits.get_offset())

        await self.slits.set_offset(1 * q.mm)
        self.assertEqual(3 * q.mm, await self.slits.get_right())
        self.assertEqual(1 * q.mm, await self.slits.get_left())


class TestGapVerticalSlits(TestCase):

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.slits = await GapVerticalSlits()

    async def test_gap_offset_and_virtual_blades(self):
        await self.slits.set_gap(4 * q.mm)
        await self.slits.set_offset(1 * q.mm)
        self.assertEqual(3 * q.mm, await self.slits.get_top())
        self.assertEqual(1 * q.mm, await self.slits.get_bottom())

        await self.slits.set_top(5 * q.mm)
        self.assertEqual(6 * q.mm, await self.slits._motor_gap.get_position())
        self.assertEqual(2 * q.mm, await self.slits._motor_offset.get_position())
        self.assertEqual(5 * q.mm, await self.slits.get_top())
        self.assertEqual(1 * q.mm, await self.slits.get_bottom())
        self.assertEqual(6 * q.mm, await self.slits.get_gap())
        self.assertEqual(2 * q.mm, await self.slits.get_offset())

        await self.slits.set_bottom(0 * q.mm)
        self.assertEqual(5 * q.mm, await self.slits.get_top())
        self.assertEqual(0 * q.mm, await self.slits.get_bottom())
        self.assertEqual(5 * q.mm, await self.slits.get_gap())
        self.assertEqual(2.5 * q.mm, await self.slits.get_offset())


class TestGapHorizontalSlits(TestCase):

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.slits = await GapHorizontalSlits()

    async def test_gap_offset_and_virtual_blades(self):
        await self.slits.set_gap(4 * q.mm)
        await self.slits.set_offset(-1 * q.mm)
        self.assertEqual(3 * q.mm, await self.slits.get_left())
        self.assertEqual(1 * q.mm, await self.slits.get_right())

        await self.slits.set_left(5 * q.mm)
        self.assertEqual(6 * q.mm, await self.slits._motor_gap.get_position())
        self.assertEqual(-2 * q.mm, await self.slits._motor_offset.get_position())
        self.assertEqual(5 * q.mm, await self.slits.get_left())
        self.assertEqual(1 * q.mm, await self.slits.get_right())
        self.assertEqual(6 * q.mm, await self.slits.get_gap())
        self.assertEqual(-2 * q.mm, await self.slits.get_offset())

        await self.slits.set_right(0 * q.mm)
        self.assertEqual(5 * q.mm, await self.slits.get_left())
        self.assertEqual(0 * q.mm, await self.slits.get_right())
        self.assertEqual(5 * q.mm, await self.slits.get_gap())
        self.assertEqual(-2.5 * q.mm, await self.slits.get_offset())
