#!/usr/bin/env python

"""Capture and restore the exact generated Nix update files across CI jobs."""

import argparse
import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

FINGERPRINT_RE = re.compile(r'\A[0-9a-f]{64}\Z')
SHA256_RE = re.compile(r'\A[0-9a-f]{64}\Z')
MKL_NIX_RE = re.compile(r'\Anix/mkl/[A-Za-z0-9][A-Za-z0-9._-]*\.nix\Z')
STATIC_FILES = (
    'flake.lock',
    'nix/wheels.nix',
    'templates/nix/flake.nix',
)


class NixBundleError(ValueError):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_fingerprint(fingerprint):
    if not isinstance(fingerprint, str) or not FINGERPRINT_RE.fullmatch(fingerprint):
        raise NixBundleError(f'Invalid Nix verification fingerprint {fingerprint!r}')
    return fingerprint


def validate_managed_path(relative):
    if relative in STATIC_FILES:
        return relative
    if MKL_NIX_RE.fullmatch(relative) and '..' not in relative:
        return relative
    raise NixBundleError(f'Path {relative!r} is outside the managed Nix update set')


def write_github_output(output_path, values):
    with Path(output_path).open('a', encoding='utf-8') as handle:
        for key, value in values.items():
            text = str(value)
            if '\n' in text or '\r' in text:
                raise NixBundleError(f'Refusing multiline output for {key!r}')
            handle.write(f'{key}={text}\n')


def managed_files_in_tree(root):
    root = Path(root)
    paths = list(STATIC_FILES)
    mkldir = root / 'nix/mkl'
    if not mkldir.is_dir() or mkldir.is_symlink():
        raise NixBundleError(f'Missing nix/mkl directory under {root}')
    for child in sorted(mkldir.iterdir()):
        if child.is_symlink() or not child.is_file():
            raise NixBundleError(
                f'Unexpected non-regular file in nix/mkl: {child.name!r}'
            )
        relative = f'nix/mkl/{child.name}'
        validate_managed_path(relative)
        paths.append(relative)
    return paths


def has_git_changes(root):
    result = subprocess.run(
        [
            'git',
            '-C',
            str(root),
            'status',
            '--porcelain',
            '--',
            'flake.lock',
            'nix/wheels.nix',
            'nix/mkl',
            'templates/nix/flake.nix',
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return bool(result.stdout.strip())


def capture_bundle(root, dest, fingerprint, *, check_git=True):
    root = Path(root)
    dest = Path(dest)
    validate_fingerprint(fingerprint)

    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    manifest = {}
    for relative in managed_files_in_tree(root):
        source = root / relative
        if source.is_symlink() or not source.is_file():
            raise NixBundleError(f'Expected regular file at {source}')
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        manifest[relative] = sha256_file(target)

    verified_file = root / 'nix/.verified'
    current_fingerprint = (
        verified_file.read_text(encoding='utf-8').strip()
        if verified_file.is_file() and not verified_file.is_symlink()
        else ''
    )
    needs_verify = not hmac.compare_digest(current_fingerprint, fingerprint)
    changed = needs_verify or (has_git_changes(root) if check_git else True)
    return {
        'changed': changed,
        'needs_verify': needs_verify,
        'fingerprint': fingerprint,
        'manifest': manifest,
    }


def parse_manifest(raw):
    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise NixBundleError('Invalid JSON in files manifest') from exc
    if not isinstance(manifest, dict) or not manifest:
        raise NixBundleError('Files manifest must be a non-empty JSON object')
    for required in STATIC_FILES:
        if required not in manifest:
            raise NixBundleError(f'Files manifest missing required file {required!r}')
    for relative, digest in manifest.items():
        validate_managed_path(relative)
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
            raise NixBundleError(f'Invalid sha256 for {relative!r}: {digest!r}')
    return manifest


def collect_bundle_files(bundle):
    bundle = Path(bundle)
    if not bundle.is_dir() or bundle.is_symlink():
        raise NixBundleError(f'Expected bundle directory at {bundle}')
    found = {}
    for dirpath, dirnames, filenames in os.walk(bundle, followlinks=False):
        current = Path(dirpath)
        for dirname in dirnames:
            if (current / dirname).is_symlink():
                raise NixBundleError(
                    f'Refusing symlink directory {dirname!r} in bundle'
                )
        for filename in filenames:
            path = current / filename
            if path.is_symlink() or not path.is_file():
                raise NixBundleError(f'Refusing non-regular file {path} in bundle')
            relative = path.relative_to(bundle).as_posix()
            validate_managed_path(relative)
            found[relative] = path
    return found


def apply_bundle(bundle, root, manifest, fingerprint=None):
    root = Path(root)
    if fingerprint is not None:
        validate_fingerprint(fingerprint)

    found = collect_bundle_files(bundle)
    if set(found) != set(manifest):
        raise NixBundleError(
            f'Bundle contents {sorted(found)} do not match manifest {sorted(manifest)}'
        )
    for relative, expected_hash in manifest.items():
        actual_hash = sha256_file(found[relative])
        if not hmac.compare_digest(actual_hash, expected_hash):
            raise NixBundleError(
                f'SHA-256 mismatch for {relative!r}: expected {expected_hash}, got {actual_hash}'
            )

    expected_mkl_names = {
        Path(relative).name for relative in manifest if relative.startswith('nix/mkl/')
    }
    mkldir = root / 'nix/mkl'
    mkldir.mkdir(parents=True, exist_ok=True)
    for existing in sorted(mkldir.glob('*.nix')):
        if existing.name not in expected_mkl_names:
            existing.unlink()

    for relative in sorted(manifest):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(found[relative], target)

    if fingerprint is not None:
        (root / 'nix/.verified').write_text(f'{fingerprint}\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)

    capture = subparsers.add_parser('capture')
    capture.add_argument('--root', default='.', type=Path)
    capture.add_argument('--dest', required=True, type=Path)
    capture.add_argument('--fingerprint-env', default='FINGERPRINT')
    capture.add_argument('--github-output', required=True, type=Path)

    apply_cmd = subparsers.add_parser('apply')
    apply_cmd.add_argument('--bundle', required=True, type=Path)
    apply_cmd.add_argument('--root', default='.', type=Path)
    apply_cmd.add_argument('--manifest-env', default='FILES_MANIFEST')
    apply_cmd.add_argument('--fingerprint-env')

    args = parser.parse_args(argv)

    if args.command == 'capture':
        fingerprint = os.environ.get(args.fingerprint_env, '').strip()
        result = capture_bundle(args.root, args.dest, fingerprint)
        compact = json.dumps(result['manifest'], separators=(',', ':'), sort_keys=True)
        write_github_output(
            args.github_output,
            {
                'changed': 'true' if result['changed'] else 'false',
                'needs_verify': 'true' if result['needs_verify'] else 'false',
                'fingerprint': result['fingerprint'],
                'files_manifest': compact,
            },
        )
        return

    if args.command == 'apply':
        raw = os.environ.get(args.manifest_env, '')
        if not raw:
            raise NixBundleError(f'Missing environment variable {args.manifest_env!r}')
        manifest = parse_manifest(raw)
        fingerprint = (
            os.environ.get(args.fingerprint_env, '').strip()
            if args.fingerprint_env
            else None
        )
        apply_bundle(args.bundle, args.root, manifest, fingerprint=fingerprint)


if __name__ == '__main__':
    main()
