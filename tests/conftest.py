import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pipeline as P  # noqa: E402


@pytest.fixture(scope="session")
def res():
    return P.run(seed=7)
