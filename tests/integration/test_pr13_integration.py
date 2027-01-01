from pathlib import Path

from benchmark.scripts.download_biomodels import portable_path


def test_downloader_accepts_paths_outside_repository(tmp_path):
    external_model = tmp_path / "models" / "BIOMD0000000001.xml"
    assert Path(portable_path(external_model)).is_absolute()
