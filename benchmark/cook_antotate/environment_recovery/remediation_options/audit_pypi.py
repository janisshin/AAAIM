"""Inspect official release metadata and wheel bytes; never install/import binaries.

Run only with the primary repository aaaim interpreter. Network reads and local
diagnostic evidence writes only. Native files remain in ignored _artifacts.
"""
from datetime import datetime, timezone
from email.parser import BytesParser
from io import BytesIO
from pathlib import Path
import hashlib
import json
import struct
import sys
import urllib.request
import urllib.parse
import zipfile

HERE = Path(__file__).resolve().parent
PRIMARY = HERE.parents[6]
assert Path(sys.executable).resolve() == (PRIMARY / 'aaaim/Scripts/python.exe').resolve()


def get(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'AAAIM-read-only-distribution-audit/1'})
    with urllib.request.urlopen(request, timeout=45) as response:
        return response.read()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pe_security(data):
    assert data[:2] == b'MZ'
    offset = struct.unpack_from('<I', data, 0x3c)[0]
    assert data[offset:offset + 4] == b'PE\0\0'
    machine = struct.unpack_from('<H', data, offset + 4)[0]
    optional = offset + 24
    magic = struct.unpack_from('<H', data, optional)[0]
    assert magic in (0x10b, 0x20b)
    directories = optional + (112 if magic == 0x20b else 96)
    address, size = struct.unpack_from('<II', data, directories + 4 * 8)
    return {'machine': hex(machine), 'optional_header_magic': hex(magic),
            'certificate_table_offset': address, 'certificate_table_bytes': size,
            'embedded_certificate_present': bool(address and size)}


def main():
    artifacts = HERE / '_artifacts'
    artifacts.mkdir(exist_ok=True)
    current = json.loads(get('https://pypi.org/pypi/python-libsbml/json'))
    versions = list(dict.fromkeys(['5.21.1', '5.21.2', current['info']['version']]))
    report = {'collected_utc': datetime.now(timezone.utc).isoformat(),
              'latest_pypi_version': current['info']['version'],
              'method': 'HTTPS PyPI JSON; wheel SHA256 verification; ZIP/PE metadata inspection only; no binary execution or package installation',
              'releases': []}
    installed = PRIMARY / 'aaaim/Lib/site-packages/libsbml/_libsbml.cp312-win_amd64.pyd'
    installed_hash = sha(installed.read_bytes())
    for version in versions:
        url = f'https://pypi.org/pypi/python-libsbml/{version}/json'
        release = json.loads(get(url))
        name = f'python_libsbml-{version}-cp312-cp312-win_amd64.whl'
        files = release['urls']
        row = {'version': version, 'metadata_url': url,
               'requires_python': release['info']['requires_python'],
               'requires_dist': release['info']['requires_dist'],
               'release_file_count': len(files),
               'linux_cp312_x86_64_wheels': [f['filename'] for f in files if 'cp312-cp312-manylinux' in f['filename'] and 'x86_64' in f['filename']],
               'windows_cp312_x86_64_filename': name}
        candidates = [f for f in files if f['filename'] == name]
        if not candidates:
            row['availability'] = 'no matching wheel in PyPI release'
            report['releases'].append(row)
            continue
        f = candidates[0]
        assert urllib.parse.urlparse(f['url']).hostname == 'files.pythonhosted.org'
        payload = get(f['url'])
        assert sha(payload) == f['digests']['sha256'] and len(payload) == f['size']
        (artifacts / name).write_bytes(payload)
        row.update({'availability': 'official project PyPI wheel retrieved',
                    'wheel_url': f['url'], 'wheel_size': len(payload),
                    'wheel_sha256': sha(payload), 'upload_time_utc': f['upload_time_iso_8601'],
                    'yanked': f['yanked'], 'native_files': []})
        with zipfile.ZipFile(BytesIO(payload)) as archive:
            metadata_name = next(n for n in archive.namelist() if n.endswith('.dist-info/METADATA'))
            metadata = BytesParser().parsebytes(archive.read(metadata_name))
            row['wheel_metadata_requires_python'] = metadata.get('Requires-Python')
            row['wheel_metadata_requires_dist'] = metadata.get_all('Requires-Dist', [])
            row['wheel_tags'] = archive.read(next(n for n in archive.namelist() if n.endswith('.dist-info/WHEEL'))).decode()
            for member in archive.namelist():
                if not member.lower().endswith(('.pyd', '.dll')):
                    continue
                data = archive.read(member)
                target = artifacts / version / Path(member).name
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(data)
                row['native_files'].append({'member': member, 'size': len(data),
                    'sha256': sha(data), 'matches_installed_extension': sha(data) == installed_hash,
                    'diagnostic_path': str(target.relative_to(HERE)), **pe_security(data)})
        report['releases'].append(row)
    (HERE / 'pypi_artifact_audit.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
