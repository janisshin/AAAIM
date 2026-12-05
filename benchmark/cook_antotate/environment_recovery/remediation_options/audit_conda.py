"""Inspect conda-forge native bytes without installing or importing the package."""
from datetime import datetime, timezone
from io import BytesIO
import json
import subprocess
import zipfile

from audit_pypi import HERE, get, sha, pe_security


def main():
    survey = json.loads((HERE / 'channel_survey.json').read_text())
    files = survey['channels']['conda_forge']['windows_py312_target_versions']
    report = {'collected_utc': datetime.now(timezone.utc).isoformat(),
              'method': 'Conda-forge API digest verification; ZIP and built-in Windows tar.exe reading only; no package/native code execution',
              'packages': []}
    for spec in files:
        version, basename = spec['version'], spec['basename']
        url = f'https://api.anaconda.org/download/conda-forge/python-libsbml/{version}/{basename}'
        payload = get(url)
        assert sha(payload) == spec['sha256']
        target_dir = HERE / '_artifacts' / f"c{version}_{spec['attrs']['build_number']}"
        target_dir.mkdir(parents=True, exist_ok=True)
        package_path = target_dir / 'package.conda'
        package_path.write_bytes(payload)
        with zipfile.ZipFile(BytesIO(payload)) as archive:
            member = next(n for n in archive.namelist() if n.startswith('pkg-') and n.endswith('.tar.zst'))
            compressed = target_dir / 'pkg.tar.zst'
            compressed.write_bytes(archive.read(member))
        names = subprocess.check_output(['C:/Windows/System32/tar.exe', '-tf', str(compressed)]).decode().splitlines()
        row = {'version': version, 'basename': basename, 'url': url,
               'package_sha256': sha(payload), 'native_files': []}
        for name in names:
            if not name.lower().endswith(('.pyd', '.dll')):
                continue
            data = subprocess.check_output(['C:/Windows/System32/tar.exe', '-xOf', str(compressed), name])
            output = target_dir / name.split('/')[-1]
            output.write_bytes(data)
            row['native_files'].append({'member': name, 'sha256': sha(data), 'size': len(data),
                'diagnostic_path': str(output.relative_to(HERE)), **pe_security(data)})
        report['packages'].append(row)
    (HERE / 'conda_artifact_audit.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
