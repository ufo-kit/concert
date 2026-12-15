from unittest import TestCase

import numpy as np
from pint.errors import DimensionalityError

from concert.quantities import q


class TestQuantities(TestCase):

    def test_unitless_value_is_not_an_angle(self):
        self.assertFalse(q.rad.is_compatible_with(1))
        self.assertFalse(q.rad.is_compatible_with(q.Quantity(1)))
        self.assertFalse(q.Quantity(1).is_compatible_with(q.rad))

        with self.assertRaises(DimensionalityError):
            q.Quantity(1).to(q.rad)

    def test_angular_units_are_convertible(self):
        self.assertTrue(q.rad.is_compatible_with(q.deg))
        self.assertAlmostEqual((180 * q.deg).to(q.rad).magnitude, np.pi)

    def test_unitless_rate_is_not_angular_velocity(self):
        self.assertFalse((q.rad / q.s).is_compatible_with(1 / q.s))

        with self.assertRaises(DimensionalityError):
            (1 / q.s).to(q.rad / q.s)
