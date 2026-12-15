"""Create, locate, copy, and remove Concert sessions.

A session is an ordinary Python module that is stored in a per-user
directory."""
import ast
import os
import sys
import shutil
from IPython.core.profiledir import ProfileDir, ProfileDirError
from IPython.paths import get_ipython_dir

from concert import get_canonical_version

_CACHED_PATH = None

_SESSION_TEMPLATE = """\"\"\"# *{doc}* session manual

## Usage

## Notes
\"\"\"

import logging
from inspect import iscoroutinefunction
import concert
concert.require("{version}")

from concert.quantities import q
from concert.session.utils import ddoc, dstate, pdoc, code_of

LOG = logging.getLogger(__name__)
MULTIINSTANCE = False
"""


def path(session=None):
    """
    Get absolute path of *session* module or base path if *session* is None.
    """
    global _CACHED_PATH

    if _CACHED_PATH is None:
        env = os.environ
        if "VIRTUAL_ENV" in env:
            env["XDG_DATA_HOME"] = os.path.join(env["VIRTUAL_ENV"], "share")

        # PyXDG resolves and caches XDG_DATA_HOME when this module is imported. Keep this import
        # after the virtual-environment override so sessions remain isolated in <venv>/share.
        import xdg.BaseDirectory  # pylint: disable=import-outside-toplevel
        _CACHED_PATH = xdg.BaseDirectory.save_data_path('concert')

    if session is None:
        return _CACHED_PATH

    return os.path.join(_CACHED_PATH, session + '.py')


def logfile_path():
    """Handle logfile path."""
    return os.path.join(path(), 'concert.log')


def create(session, imports=()):
    """Create a template with *session* name and write it.

    For each name in *imports* try to load it and insert `from
    concert.processes.name import *` into the session file.

    .. note:: This will *always* overwrite session.
    """
    template = _SESSION_TEMPLATE.format(version=get_canonical_version(), doc=session)

    def _module_exists(module_name):
        try:
            __import__(module_name)
            return True
        except ImportError:
            return False

    for module in imports:
        module_name = f'concert.processes.{module}'

        if _module_exists(module_name):
            template += f'from {module_name} import *'
        else:
            print(f"{module_name} not found.")

    if not os.path.exists(path()):
        os.mkdir(path())

    with open(path(session), 'w') as session_file:
        session_file.write(template)


def remove(session):
    """Remove a *session* and the corresponding profile directory."""
    if exists(session):
        os.unlink(path(session))
    try:
        profile_folder = ProfileDir.find_profile_dir_by_name(get_ipython_dir(),
                                                             f"concert_{session}")
        shutil.rmtree(profile_folder.location)
    except ProfileDirError:
        # This can happen if the session was created with an older version or was never started.
        pass


def move(source, target):
    """Move *source* to *target*, preserving its IPython profile."""
    if os.path.lexists(path(target)):
        raise FileExistsError(f'Target session already exists: {path(target)}')
    profile_root = get_ipython_dir()
    source_profile = os.path.join(profile_root, f'profile_concert_{source}')
    target_profile = os.path.join(profile_root, f'profile_concert_{target}')
    if os.path.lexists(target_profile):
        raise FileExistsError(f'Target session profile already exists: {target_profile}')
    moved_profile = os.path.isdir(source_profile)
    if moved_profile:
        os.rename(source_profile, target_profile)
    try:
        os.rename(path(source), path(target))
    except Exception:
        if moved_profile:
            os.rename(target_profile, source_profile)
        raise


def copy(source, target):
    """Copy *source* to *target*."""
    shutil.copy(path(source), path(target))


def get_docstring(filename):
    """Get docstring of a source code file stored in *filename*."""
    if not os.path.exists(filename):
        # Just the session name, find the actual path
        filename = path(filename)

    with open(filename) as session_file:
        session_code = session_file.read()
    tree = ast.parse(session_code)
    return ast.get_docstring(tree)


def is_multiinstance(filename):
    """Search for the MULTIINSTANCE assignment in *filename* and return its value."""
    if not os.path.exists(filename):
        # Just the session name, find the actual path
        filename = path(filename)

    with open(filename) as session_file:
        tree = ast.parse(session_file.read())

    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == "MULTIINSTANCE"
                   for target in targets):
                return ast.literal_eval(node.value)

    # If MULTIINSTANCE is not specified be conservative and return False
    return False


def get_device_locks(filename):
    """Search for the DEVICE_LOCKS assignment in *filename* and return its value."""
    if not os.path.exists(filename):
        # Just the session name, find the actual path
        filename = path(filename)

    with open(filename) as session_file:
        tree = ast.parse(session_file.read())

    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == "DEVICE_LOCKS"
                   for target in targets):
                value = ast.literal_eval(node.value)
                if isinstance(value, (list, tuple)):
                    return list(value)
                break

    # If DEVICE_LOCKS is not specified, be conservative and return an empty list
    return []


def get_existing():
    """Get all existing session names."""
    sessions = [f for f in os.listdir(path()) if f.endswith('.py')]
    return [os.path.splitext(f)[0] for f in sessions]


def exists(session):
    """Check if *session* already exists."""
    return os.access(path(session), os.R_OK)


def exit_if_not_exists(session):
    """Exit if *session* does not exist with a message."""
    if not exists(session):
        message = "Session `{0}' does not exist. Run `concert init {0}' first."
        sys.exit(message.format(session))
