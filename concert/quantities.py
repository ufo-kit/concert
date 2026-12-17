"""Physical quantity and unit definitions."""

import pint
from pint.errors import DimensionalityError
from pint.util import to_units_container


def _has_angle_dimension(registry, units):
    """Return whether *units* contain a non-cancelled angular component."""
    units = to_units_container(units, registry)
    return bool(registry._get_root_units(units)[1].get('radian', 0))


def _get_units(registry, value):
    if isinstance(value, (pint.Quantity, pint.Unit)):
        return value._units
    if isinstance(value, str):
        return registry.parse_units(value)._units
    return {}


class UnitRegistry(pint.UnitRegistry):
    """Pint registry which does not treat unitless values as angles."""

    def convert(self, value, src, dst, inplace=False, **ctx_kwargs):
        src = to_units_container(src, self)
        dst = to_units_container(dst, self)
        if _has_angle_dimension(self, src) != _has_angle_dimension(self, dst):
            raise DimensionalityError(
                src, dst, extra_msg=': explicit angular units are required')
        return super().convert(value, src, dst, inplace=inplace, **ctx_kwargs)


q = UnitRegistry()


class Quantity(q.Quantity):
    def is_compatible_with(self, other, *contexts, **ctx_kwargs):
        if (_has_angle_dimension(self._REGISTRY, self._units) !=
                _has_angle_dimension(self._REGISTRY, _get_units(self._REGISTRY, other))):
            return False
        return super().is_compatible_with(other, *contexts, **ctx_kwargs)


class Unit(q.Unit):
    def is_compatible_with(self, other, *contexts, **ctx_kwargs):
        if (_has_angle_dimension(self._REGISTRY, self._units) !=
                _has_angle_dimension(self._REGISTRY, _get_units(self._REGISTRY, other))):
            return False
        return super().is_compatible_with(other, *contexts, **ctx_kwargs)


q.Quantity = Quantity
q.Unit = Unit

q.define('pixel = 1 * count = px')

q.define('fraction = [] = frac')
q.define('percent = 1e-2 frac = pct')
