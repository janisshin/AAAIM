"""Read repository/package metadata and public channel indexes; install nothing."""
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
import re
import urllib.parse

from audit_pypi import HERE, PRIMARY, get, sha


def main():
    result = {'collected_utc': datetime.now(timezone.utc).isoformat(), 'channels': {}}
    for key, url in [
        ('conda_forge', 'https://api.anaconda.org/package/conda-forge/python-libsbml'),
        ('sourceforge', 'https://sourceforge.net/projects/sbml/files/libsbml/')]:
        try:
            payload = get(url)
            row = {'url': url, 'response_sha256': sha(payload)}
            if key == 'conda_forge':
                data = json.loads(payload)
                row['latest_version'] = data.get('latest_version')
                row['versions'] = data.get('versions')
                row['windows_py312_target_versions'] = [
                    {k: f.get(k) for k in ('basename', 'version', 'sha256', 'upload_time', 'attrs')}
                    for f in data.get('files', [])
                    if f.get('version') in ('5.21.1', '5.21.2', '5.22.0')
                    and f.get('basename', '').startswith('win-64/')
                    and 'py312' in f.get('basename', '')]
            else:
                text = payload.decode('utf-8', errors='replace')
                row['listed_version_paths'] = sorted(set(re.findall(r'/projects/sbml/files/libsbml/(5\.[0-9]+\.[0-9]+[^/"<>]*)/', text)))
                row['challenge_detected'] = 'Just a moment' in text
            result['channels'][key] = row
        except Exception as exc:
            result['channels'][key] = {'url': url, 'error': str(exc)}
    result['installed_reverse_libsbml_requirements'] = [
        {'distribution': d.metadata['Name'], 'version': d.version,
         'requirements': [r for r in (d.requires or []) if 'libsbml' in r.lower()]}
        for d in metadata.distributions() if any('libsbml' in r.lower() for r in (d.requires or []))]
    result['repository_requirement_lines'] = {}
    case = HERE.parents[1]
    for path in [case.parents[1] / 'requirements.txt', case / 'staged/requirements-species-current.txt']:
        result['repository_requirement_lines'][str(path.relative_to(case.parents[1]))] = [
            line for line in path.read_text().splitlines() if 'libsbml' in line.lower()]
    result['linux_metadata_candidates'] = {}
    for name, version in [('llguidance', '1.9.1'), ('bitsandbytes', '0.48.1'), ('antimony', '3.1.3')]:
        url = f'https://pypi.org/pypi/{name}/{version}/json'
        data = json.loads(get(url))
        result['linux_metadata_candidates'][name] = {
            'version': version, 'url': url, 'requires_python': data['info']['requires_python'],
            'requires_dist': data['info']['requires_dist'],
            'wheels': [{k: f[k] for k in ('filename', 'digests', 'size', 'url')}
                       for f in data['urls'] if 'manylinux' in f['filename'] and 'x86_64' in f['filename']
                       and any(tag in f['filename'] for tag in ('cp312', 'cp39-abi3', 'py3-none'))]}
    torch_url = 'https://download.pytorch.org/whl/cu128/torch/'
    index = get(torch_url).decode()
    result['pytorch_linux_candidates'] = {
        'url': torch_url, 'index_sha256': sha(index.encode()),
        'filenames': sorted(set(urllib.parse.unquote(x) for x in re.findall(r'>([^<]+)</a>', index)
                                if 'torch-2.7.1' in x and 'cp312-cp312-manylinux' in x and 'x86_64' in x))}
    (HERE / 'channel_survey.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
