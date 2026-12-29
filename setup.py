import os
import shutil
import sysconfig

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

# Some portable CPython builds record a compiler missing on the host.
if os.name == "posix":
    for key, fallback in [("CXX", "g++"), ("CC", "gcc")]:
        recorded = (sysconfig.get_config_var(key) or "").split()
        if recorded and not shutil.which(recorded[0]) and shutil.which(fallback):
            os.environ.setdefault(key, fallback)

setup(
    ext_modules=[
        Pybind11Extension(
            "hedge._switch", ["native/module.cpp"], depends=["native/group.hpp"], cxx_std=20
        )
    ]
)
