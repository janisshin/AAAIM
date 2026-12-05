"""Non-destructive libSBML import/native-loader diagnostic; no remediation."""
import base64
import ctypes
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import struct
import sys
import traceback
import argparse


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def collect(load_native=True):
    dist=metadata.distribution('python-libsbml')
    package=Path(dist.locate_file('libsbml'))
    binaries=list(package.glob('*libsbml*.pyd'))
    result={'executable':sys.executable,'python_version':sys.version,'architecture_bits':struct.calcsize('P')*8,
        'platform_machine':platform.machine(),'sys_prefix':sys.prefix,'base_prefix':sys.base_prefix,
        'base_executable':getattr(sys,'_base_executable',None),
        'python_libsbml_version':dist.version,'distribution_metadata':str(dist._path),
        'package_path':str(package),'native_files':[],
        'installation':{'installer':dist.read_text('INSTALLER'),'direct_url_present':dist.read_text('direct_url.json') is not None},
        'pythonpath_present':bool(os.environ.get('PYTHONPATH')),
        'path_directories':[p for p in os.environ.get('PATH','').split(os.pathsep) if p],
        'security_or_package_changes_performed':False}
    for binary in binaries:
        expected=None
        for entry in dist.files or []:
            if Path(dist.locate_file(entry)).resolve()==binary.resolve() and entry.hash and entry.hash.mode=='sha256':
                expected=base64.urlsafe_b64decode(entry.hash.value+'='*(-len(entry.hash.value)%4)).hex()
        result['native_files'].append({'path':str(binary),'bytes':binary.stat().st_size,'sha256':sha(binary),
            'record_sha256':expected,'matches_installed_record':expected==sha(binary),
            'mtime_ns':binary.stat().st_mtime_ns})
    if not load_native:
        return result
    try:
        import libsbml
        import libsbml._libsbml
        result['import']={'status':'success','version':libsbml.getLibSBMLDottedVersion(),
                          'package_file':libsbml.__file__,'native_file':libsbml._libsbml.__file__}
    except Exception as exc:
        result['import']={'status':'failed','exception_type':type(exc).__name__,'exception':str(exc),
                          'winerror':getattr(exc,'winerror',None),'errno':getattr(exc,'errno',None),
                          'traceback':traceback.format_exc()}
        if binaries:
            try:
                ctypes.WinDLL(str(binaries[0]))
                result['native_loader']={'status':'success'}
            except OSError as native:
                result['native_loader']={'status':'failed','exception':str(native),
                    'winerror':native.winerror,'errno':native.errno,'hresult':hex(0x80070000 | (native.winerror or 0))}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata-only',action='store_true')
    args=parser.parse_args()
    print(json.dumps(collect(not args.metadata_only),indent=2))


if __name__=='__main__':
    main()
