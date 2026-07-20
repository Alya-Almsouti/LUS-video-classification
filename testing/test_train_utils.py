"""
Unit tests for utils/train.py::configure_mask_df.

Tests verify:
- Only rows where valid=True are returned
- mask_number column contains integers parsed from the filename (stem)
- Path replacement substitutions work correctly (root prefix and /z<n>/ -> /Z<n>/)
"""

import io
import pandas as pd
import pytest

from utils.train import configure_mask_df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_cfg(csv_content: str, frames_root: str, tmp_path) -> dict:
    """Write *csv_content* to a temp file and return a minimal cfg dict."""
    csv_file = tmp_path / "mask_paths.csv"
    csv_file.write_text(csv_content)
    return {
        "mask_paths_csv_path": str(csv_file),
        "frames_root": frames_root,
    }


# ---------------------------------------------------------------------------
# Tests: valid filtering
# ---------------------------------------------------------------------------

class TestValidFiltering:
    """configure_mask_df must return only rows where valid == True."""

    def test_returns_only_valid_true_rows(self, tmp_path):
        csv = (
            "mask_path,valid\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient1/Z1/001.png,True\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient2/Z2/002.png,False\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient3/Z3/003.png,True\n"
        )
        cfg = _make_cfg(csv, "/frames", tmp_path)
        result = configure_mask_df(cfg)

        assert len(result) == 2
        assert result["valid"].all()

    def test_all_valid_true_returns_all_rows(self, tmp_path):
        csv = (
            "mask_path,valid\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient1/Z1/010.png,True\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient2/Z2/020.png,True\n"
        )
        cfg = _make_cfg(csv, "/frames", tmp_path)
        result = configure_mask_df(cfg)

        assert len(result) == 2

    def test_all_valid_false_returns_empty_dataframe(self, tmp_path):
        csv = (
            "mask_path,valid\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient1/Z1/001.png,False\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient2/Z2/002.png,False\n"
        )
        cfg = _make_cfg(csv, "/frames", tmp_path)
        result = configure_mask_df(cfg)

        assert len(result) == 0

    def test_no_valid_column_raises(self, tmp_path):
        csv = (
            "mask_path\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient1/Z1/001.png\n"
        )
        cfg = _make_cfg(csv, "/frames", tmp_path)
        with pytest.raises((KeyError, TypeError)):
            configure_mask_df(cfg)


# ---------------------------------------------------------------------------
# Tests: mask_number integer parsing
# ---------------------------------------------------------------------------

class TestMaskNumberParsing:
    """mask_number must be an integer column parsed from the filename stem."""

    def test_mask_number_dtype_is_integer(self, tmp_path):
        csv = (
            "mask_path,valid\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient1/Z1/042.png,True\n"
        )
        cfg = _make_cfg(csv, "/frames", tmp_path)
        result = configure_mask_df(cfg)

        assert pd.api.types.is_integer_dtype(result["mask_number"]), (
            f"Expected integer dtype, got {result['mask_number'].dtype}"
        )

    def test_mask_number_matches_filename_stem(self, tmp_path):
        csv = (
            "mask_path,valid\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient1/Z1/007.png,True\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient2/Z2/123.png,True\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient3/Z3/999.png,True\n"
        )
        cfg = _make_cfg(csv, "/frames", tmp_path)
        result = configure_mask_df(cfg)

        assert list(result["mask_number"]) == [7, 123, 999]

    def test_mask_number_leading_zeros_parsed_correctly(self, tmp_path):
        # e.g. "001" should parse to integer 1, not raise
        csv = (
            "mask_path,valid\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient1/Z1/001.png,True\n"
        )
        cfg = _make_cfg(csv, "/frames", tmp_path)
        result = configure_mask_df(cfg)

        assert result["mask_number"].iloc[0] == 1

    def test_invalid_rows_excluded_before_mask_number_parsing(self, tmp_path):
        # invalid rows should be dropped; only valid rows get mask_number
        csv = (
            "mask_path,valid\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient1/Z1/010.png,True\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient2/Z2/020.png,False\n"
            "/data/nvme1/alyaalmsouti/Lung_Database_Point/patient3/Z3/030.png,True\n"
        )
        cfg = _make_cfg(csv, "/frames", tmp_path)
        result = configure_mask_df(cfg)

        assert list(result["mask_number"]) == [10, 30]


# ---------------------------------------------------------------------------
# Tests: path substitutions
# ---------------------------------------------------------------------------

class TestPathSubstitution:
    """configure_mask_df must replace the machine-specific prefix and
    normalise /z<n>/ → /Z<n>/ in mask_path."""

    OLD_PREFIX = "/data/nvme1/alyaalmsouti/Lung_Database_Point"

    def test_root_prefix_is_replaced(self, tmp_path):
        csv = (
            "mask_path,valid\n"
            f"{self.OLD_PREFIX}/patient1/Z1/001.png,True\n"
        )
        frames_root = "/new/frames/root"
        cfg = _make_cfg(csv, frames_root, tmp_path)
        result = configure_mask_df(cfg)

        path = result["mask_path"].iloc[0]
        assert path.startswith(frames_root), f"Path should start with frames_root: {path}"
        assert self.OLD_PREFIX not in path, f"Old prefix should be gone: {path}"

    def test_lowercase_z_directory_is_uppercased(self, tmp_path):
        # /z3/ in the source CSV should become /Z3/ after substitution
        csv = (
            "mask_path,valid\n"
            f"{self.OLD_PREFIX}/patient1/z3/001.png,True\n"
        )
        cfg = _make_cfg(csv, "/frames", tmp_path)
        result = configure_mask_df(cfg)

        path = result["mask_path"].iloc[0]
        assert "/Z3/" in path, f"Expected /Z3/ in path, got: {path}"
        assert "/z3/" not in path, f"Lowercase /z3/ should have been replaced: {path}"

    def test_uppercase_z_directory_unchanged(self, tmp_path):
        # Already upper-case /Z1/ should remain unchanged by the regex
        csv = (
            "mask_path,valid\n"
            f"{self.OLD_PREFIX}/patient1/Z1/001.png,True\n"
        )
        cfg = _make_cfg(csv, "/frames", tmp_path)
        result = configure_mask_df(cfg)

        path = result["mask_path"].iloc[0]
        assert "/Z1/" in path, f"Expected /Z1/ in path, got: {path}"

    def test_multiple_rows_all_paths_substituted(self, tmp_path):
        csv = (
            "mask_path,valid\n"
            f"{self.OLD_PREFIX}/patient1/z1/010.png,True\n"
            f"{self.OLD_PREFIX}/patient2/z2/020.png,True\n"
            f"{self.OLD_PREFIX}/patient3/Z3/030.png,True\n"
        )
        frames_root = "/my/data"
        cfg = _make_cfg(csv, frames_root, tmp_path)
        result = configure_mask_df(cfg)

        for path in result["mask_path"]:
            assert path.startswith(frames_root), f"Missing prefix replacement: {path}"
            assert self.OLD_PREFIX not in path
            # check lowercase z was uppercased
            import re
            assert not re.search(r"/z\d+/", path), f"Lowercase zone dir found: {path}"

    def test_frames_root_with_trailing_slash(self, tmp_path):
        # frames_root values with a trailing slash should still produce a clean path
        csv = (
            "mask_path,valid\n"
            f"{self.OLD_PREFIX}/patient1/Z1/001.png,True\n"
        )
        frames_root = "/frames/root/"  # trailing slash
        cfg = _make_cfg(csv, frames_root, tmp_path)
        result = configure_mask_df(cfg)

        path = result["mask_path"].iloc[0]
        # The replacement is literal string substitution; just verify old prefix gone
        assert self.OLD_PREFIX not in path

    def test_zone_numbers_with_multiple_digits(self, tmp_path):
        # e.g. /z10/ → /Z10/
        csv = (
            "mask_path,valid\n"
            f"{self.OLD_PREFIX}/patient1/z10/050.png,True\n"
        )
        cfg = _make_cfg(csv, "/frames", tmp_path)
        result = configure_mask_df(cfg)

        path = result["mask_path"].iloc[0]
        assert "/Z10/" in path, f"Expected /Z10/ in path, got: {path}"
