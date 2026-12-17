"""Commands provided by optional Concert extensions."""

from . import spyder, tango

plugins = []
plugins.append(spyder.SpyderCommand())
plugins.append(tango.TangoCommand())
