import os
import sys

# Make the ale package (one level up) and the test helpers importable.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: slower tests (e.g. starting worker processes)")
