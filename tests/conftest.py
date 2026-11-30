"""Shared pytest setup.

The instructor's starter test `test_student_core_stubs_raise_not_implemented`
checks that the AI functions are still empty stubs. Now that the AI core is
implemented it must fail by design, so it is marked as an expected failure
instead of being edited or deleted.
"""
import pytest


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.name == "test_student_core_stubs_raise_not_implemented":
            item.add_marker(pytest.mark.xfail(reason="AI core is implemented; starter stubs are gone", strict=True))
