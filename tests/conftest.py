import sys

import pytest


@pytest.fixture(autouse=True)
def restore_script_entrypoint():
    """Streamlit AppTest replaces the module Windows spawn uses to start workers."""
    main = sys.modules["__main__"]
    yield
    sys.modules["__main__"] = main
