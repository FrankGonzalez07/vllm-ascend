# SPDX-License-Identifier: Apache-2.0
"""CPU tests for feature labels recorded by the internal DP multi-node runner."""

import ast
import json
import shlex
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.cpu_test

REPO = Path(__file__).resolve().parents[3]


def _load_extract_features():
    # The E2E runner imports hardware-dependent fixtures at module level.
    # Load only the functions and constants used by feature extraction.
    sources = {
        "tests/e2e/common/spec_decode.py": {
            "SPECULATIVE_CONFIG_FLAGS",
            "split_server_cmd",
            "extract_flag_value",
            "parse_json_flag",
            "get_speculative_config",
        },
        "tests/e2e/common/multi_node/internal_dp/runner.py": {
            "_FEATURE_ENVS",
            "_FEATURE_CONFIGS",
            "_extract_features",
        },
    }
    namespace = {"__name__": __name__, "Any": Any, "json": json, "shlex": shlex}
    for path, names in sources.items():
        tree = ast.parse((REPO / path).read_text(encoding="utf-8"))
        body = []
        for node in tree.body:
            name = None
            if isinstance(node, ast.FunctionDef):
                name = node.name
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                name = node.target.id
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
            if name in names:
                body.append(node)
        exec(
            compile(ast.Module(body=body, type_ignores=[]), str(REPO / path), "exec"),
            namespace,
        )
    return namespace["_extract_features"]


@pytest.fixture(scope="module")
def extract_features():
    return _load_extract_features()


@pytest.mark.parametrize("flag", ["--additional-config", "--additional_config"])
@pytest.mark.parametrize(
    "config,expected",
    [
        ({"weight_nz_mode": 1}, ["weight_nz_layout"]),
        ({"weight_nz_mode": 2}, ["weight_nz_layout"]),
        ({"weight_nz_mode": 0}, []),
        ({}, []),
        (
            {"weight_nz_mode": 2, "enable_fused_mc2": 1},
            ["fused_mc2", "weight_nz_layout"],
        ),
    ],
)
@pytest.mark.parametrize("as_string", [False, True])
def test_internal_dp_records_weight_nz_mode(extract_features, flag, config, expected, as_string):
    command = ["vllm", "serve", "model", flag, json.dumps(config)]
    if as_string:
        command = shlex.join(command)
    assert extract_features(command, {}) == expected
