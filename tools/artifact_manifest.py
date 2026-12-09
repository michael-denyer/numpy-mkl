#!/usr/bin/env python

"""Record and verify exact GitHub Actions wheel artifact IDs and SHA-256 digests."""

import argparse
import hashlib
import hmac
import json
import os
import re
from pathlib import Path

import requests

API_BASE = 'https://api.github.com'
REQUESTS_TIMEOUT = 45
SHA256_RE = re.compile(r'\A[0-9a-f]{64}\Z')
DIGEST_RE = re.compile(r'\Asha256:[0-9a-f]{64}\Z')
GITHUB_REPO_RE = re.compile(r'\A[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z')
RUN_ID_RE = re.compile(r'\A[0-9]+\Z')


class ManifestError(ValueError):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_github_output(output_path, values):
    with Path(output_path).open('a', encoding='utf-8') as handle:
        for key, value in values.items():
            text = str(value)
            if '\n' in text or '\r' in text:
                raise ManifestError(f'Refusing multiline output for {key!r}')
            handle.write(f'{key}={text}\n')


def parse_matrix_coordinates(matrix):
    if not isinstance(matrix, dict) or not isinstance(matrix.get('include'), list):
        raise ManifestError('Matrix JSON must be an object with an include list')
    coords = []
    seen = set()
    for entry in matrix['include']:
        if not isinstance(entry, dict):
            raise ManifestError(f'Invalid matrix entry: {entry!r}')
        py = entry.get('python_version')
        runner_os = entry.get('os')
        if (
            not isinstance(py, str)
            or not py
            or not isinstance(runner_os, str)
            or not runner_os
        ):
            raise ManifestError(f'Matrix entry missing python_version/os: {entry!r}')
        key = f'{py}-{runner_os}'
        if key in seen:
            raise ManifestError(f'Duplicate matrix coordinate {key!r}')
        seen.add(key)
        coords.append((key, py, runner_os))
    if not coords:
        raise ManifestError('Matrix contains no build coordinates')
    return coords


def fetch_run_artifacts(repo, run_id, token, api_base=API_BASE):
    if not GITHUB_REPO_RE.fullmatch(repo):
        raise ManifestError(f'Invalid GitHub repository {repo!r}')
    if not RUN_ID_RE.fullmatch(str(run_id)):
        raise ManifestError(f'Invalid workflow run ID {run_id!r}')
    if not token:
        raise ManifestError('Missing GitHub token for artifact API lookup')

    headers = {
        'Accept': 'application/vnd.github+json',
        'Authorization': f'Bearer {token}',
        'X-GitHub-Api-Version': '2022-11-28',
    }
    artifacts = []
    page = 1
    while True:
        url = f'{api_base}/repos/{repo}/actions/runs/{run_id}/artifacts'
        response = requests.get(
            url,
            headers=headers,
            params={'per_page': 100, 'page': page},
            timeout=REQUESTS_TIMEOUT,
        )
        if response.status_code != 200:  # noqa: PLR2004
            raise ManifestError(
                f'GitHub artifact lookup failed with HTTP {response.status_code}'
            )
        payload = response.json()
        batch = payload.get('artifacts')
        if not isinstance(batch, list):
            raise ManifestError('GitHub artifact API response missing artifacts list')
        artifacts.extend(batch)
        total = payload.get('total_count', len(artifacts))
        if len(batch) < 100 or len(artifacts) >= total:  # noqa: PLR2004
            break
        page += 1
    return artifacts


def locate_artifacts(package, matrix, artifacts):
    coords = parse_matrix_coordinates(matrix)
    active = [a for a in artifacts if not a.get('expired', False)]
    located = {}
    for key, py, runner_os in coords:
        expected_name = f'{package}-{py}-{runner_os}'
        matches = [a for a in active if a.get('name') == expected_name]
        if len(matches) != 1:
            raise ManifestError(
                f'Expected exactly one active artifact named {expected_name!r}, '
                f'found {len(matches)}'
            )
        artifact = matches[0]
        artifact_id = artifact.get('id')
        digest = artifact.get('digest')
        if (
            isinstance(artifact_id, bool)
            or not isinstance(artifact_id, int)
            or artifact_id <= 0
        ):
            raise ManifestError(
                f'Artifact {expected_name!r} has invalid id {artifact_id!r}'
            )
        if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
            raise ManifestError(
                f'Artifact {expected_name!r} has invalid digest {digest!r}'
            )
        located[key] = {
            'name': expected_name,
            'id': artifact_id,
            'digest': digest,
            'python_version': py,
            'os': runner_os,
        }
    return located


def list_strict_regular_files(directory):
    if not directory.is_dir() or directory.is_symlink():
        raise ManifestError(f'Expected directory at {directory}')
    files = {}
    for child in sorted(directory.iterdir()):
        if child.is_symlink() or not child.is_file():
            raise ManifestError(
                f'Unexpected non-regular entry {child.name!r} in {directory}'
            )
        files[child.name] = child
    return files


def finalize_manifest(package, located, directory):
    if not located:
        raise ManifestError('Located artifact set is empty')
    directory = Path(directory)
    if not directory.is_dir() or directory.is_symlink():
        raise ManifestError(f'Expected artifact download directory at {directory}')

    single = len(located) == 1
    if not single:
        expected_dirs = {entry['name'] for entry in located.values()}
        actual_entries = {child.name: child for child in directory.iterdir()}
        if set(actual_entries) != expected_dirs:
            raise ManifestError(
                f'Downloaded artifact directories {sorted(actual_entries)} '
                f'do not match expected {sorted(expected_dirs)}'
            )
        for child in actual_entries.values():
            if child.is_symlink() or not child.is_dir():
                raise ManifestError(f'Expected directory for artifact {child.name!r}')

    manifest = {}
    for key in sorted(located):
        entry = located[key]
        target_dir = directory if single else directory / entry['name']
        files = list_strict_regular_files(target_dir)
        expected_meta = (
            f'versions-{package}-{entry["python_version"]}-{entry["os"]}.json'
        )
        wheels = [name for name in files if name.endswith('.whl')]
        if len(wheels) != 1 or set(files) != {wheels[0], expected_meta}:
            raise ManifestError(
                f'Artifact {entry["name"]!r} must contain exactly one wheel and '
                f'{expected_meta!r}, found {sorted(files)}'
            )
        wheel_name = wheels[0]
        manifest[key] = {
            'id': entry['id'],
            'digest': entry['digest'],
            'wheel': {
                'name': wheel_name,
                'sha256': sha256_file(files[wheel_name]),
            },
            'metadata': {
                'name': expected_meta,
                'sha256': sha256_file(files[expected_meta]),
            },
        }
    return manifest


def validate_manifest_entry(coord, entry):
    if not isinstance(entry, dict):
        raise ManifestError(f'Invalid manifest entry for {coord!r}')
    artifact_id = entry.get('id')
    digest = entry.get('digest')
    if (
        isinstance(artifact_id, bool)
        or not isinstance(artifact_id, int)
        or artifact_id <= 0
    ):
        raise ManifestError(f'Invalid artifact id for {coord!r}: {artifact_id!r}')
    if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
        raise ManifestError(f'Invalid artifact digest for {coord!r}: {digest!r}')
    for kind in ('wheel', 'metadata'):
        record = entry.get(kind)
        if not isinstance(record, dict):
            raise ManifestError(f'Missing {kind} digest record for {coord!r}')
        name = record.get('name')
        sha256 = record.get('sha256')
        if (
            not isinstance(name, str)
            or not name
            or '/' in name
            or '\\' in name
            or name in {'.', '..'}
        ):
            raise ManifestError(f'Invalid {kind} filename for {coord!r}: {name!r}')
        if not isinstance(sha256, str) or not SHA256_RE.fullmatch(sha256):
            raise ManifestError(f'Invalid {kind} sha256 for {coord!r}: {sha256!r}')
    return entry


def parse_manifest(raw, label):
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ManifestError(f'Invalid JSON in {label} manifest') from exc
    if not isinstance(data, dict) or not data:
        raise ManifestError(f'{label} manifest must be a non-empty JSON object')
    for coord, entry in data.items():
        validate_manifest_entry(coord, entry)
    return data


def lookup_artifact_id(manifest, coord, label):
    if coord not in manifest:
        raise ManifestError(f'{label} manifest missing coordinate {coord!r}')
    return str(manifest[coord]['id'])


def verify_directory(manifest, coord, directory, label):
    if coord not in manifest:
        raise ManifestError(f'{label} manifest missing coordinate {coord!r}')
    entry = manifest[coord]
    files = list_strict_regular_files(Path(directory))
    expected = {
        entry['wheel']['name']: entry['wheel']['sha256'],
        entry['metadata']['name']: entry['metadata']['sha256'],
    }
    if set(files) != set(expected):
        raise ManifestError(
            f'{label} directory {directory} files {sorted(files)} '
            f'do not match recorded manifest {sorted(expected)}'
        )
    for name, expected_hash in expected.items():
        actual_hash = sha256_file(files[name])
        if not hmac.compare_digest(actual_hash, expected_hash):
            raise ManifestError(
                f'SHA-256 mismatch for {name!r}: expected {expected_hash}, got {actual_hash}'
            )


def collect_release_expectations(matrix, manifests):
    coords = [key for key, _, _ in parse_matrix_coordinates(matrix)]
    coord_set = set(coords)
    artifact_ids = []
    seen_ids = set()
    expected_files = {}

    for label, manifest in manifests:
        if set(manifest) != coord_set:
            raise ManifestError(
                f'{label} manifest coordinates {sorted(manifest)} '
                f'do not match matrix {sorted(coord_set)}'
            )
        for coord in coords:
            entry = manifest[coord]
            artifact_id = entry['id']
            if artifact_id in seen_ids:
                raise ManifestError(
                    f'Duplicate artifact id {artifact_id} across manifests'
                )
            seen_ids.add(artifact_id)
            artifact_ids.append(str(artifact_id))
            for kind in ('wheel', 'metadata'):
                name = entry[kind]['name']
                if name in expected_files:
                    raise ManifestError(f'Duplicate release filename {name!r}')
                expected_files[name] = entry[kind]['sha256']

    return artifact_ids, expected_files


def verify_release_directory(matrix, manifests, directory):
    _, expected_files = collect_release_expectations(matrix, manifests)
    files = list_strict_regular_files(Path(directory))
    if set(files) != set(expected_files):
        raise ManifestError(
            f'Release directory {directory} files {sorted(files)} '
            f'do not match recorded manifests {sorted(expected_files)}'
        )
    for name, expected_hash in expected_files.items():
        actual_hash = sha256_file(files[name])
        if not hmac.compare_digest(actual_hash, expected_hash):
            raise ManifestError(
                f'Release SHA-256 mismatch for {name!r}: '
                f'expected {expected_hash}, got {actual_hash}'
            )


def read_env_required(name):
    value = os.environ.get(name, '')
    if not value:
        raise ManifestError(f'Required environment variable {name!r} is empty')
    return value


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)

    locate = subparsers.add_parser('locate')
    locate.add_argument('--package', required=True)
    locate.add_argument('--matrix-env', default='MATRIX')
    locate.add_argument('--repo-env', default='GITHUB_REPOSITORY')
    locate.add_argument('--run-id-env', default='GITHUB_RUN_ID')
    locate.add_argument('--token-env', default='GITHUB_TOKEN')
    locate.add_argument('--output', required=True, type=Path)
    locate.add_argument('--github-output', type=Path)

    finalize = subparsers.add_parser('finalize')
    finalize.add_argument('--package', required=True)
    finalize.add_argument('--located', required=True, type=Path)
    finalize.add_argument('--dir', required=True, type=Path)
    finalize.add_argument('--github-output', required=True, type=Path)

    lookup = subparsers.add_parser('lookup')
    lookup.add_argument('--coord', required=True)
    lookup.add_argument('--manifest', action='append', required=True)
    lookup.add_argument('--github-output', required=True, type=Path)

    verify = subparsers.add_parser('verify')
    verify.add_argument('--coord', required=True)
    verify.add_argument('--manifest-env', required=True)
    verify.add_argument('--dir', required=True, type=Path)
    verify.add_argument('--label', required=True)

    release_ids = subparsers.add_parser('release-ids')
    release_ids.add_argument('--matrix-env', default='MATRIX')
    release_ids.add_argument('--manifest-env', action='append', required=True)
    release_ids.add_argument('--github-output', required=True, type=Path)

    verify_release = subparsers.add_parser('verify-release')
    verify_release.add_argument('--matrix-env', default='MATRIX')
    verify_release.add_argument('--manifest-env', action='append', required=True)
    verify_release.add_argument('--dir', required=True, type=Path)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.command == 'locate':
        matrix = json.loads(read_env_required(args.matrix_env))
        artifacts = fetch_run_artifacts(
            read_env_required(args.repo_env),
            read_env_required(args.run_id_env),
            read_env_required(args.token_env),
        )
        located = locate_artifacts(args.package, matrix, artifacts)
        args.output.write_text(json.dumps(located, indent=2, sort_keys=True) + '\n')
        ids = ','.join(str(located[key]['id']) for key in sorted(located))
        if args.github_output:
            write_github_output(args.github_output, {'artifact_ids': ids})
        return

    if args.command == 'finalize':
        located = json.loads(args.located.read_text(encoding='utf-8'))
        manifest = finalize_manifest(args.package, located, args.dir)
        compact = json.dumps(manifest, separators=(',', ':'), sort_keys=True)
        write_github_output(args.github_output, {'artifacts': compact})
        for coord, entry in manifest.items():
            print(
                f'{coord}: id={entry["id"]} wheel={entry["wheel"]["name"]} '
                f'sha256={entry["wheel"]["sha256"]}'
            )
        return

    if args.command == 'lookup':
        outputs = {}
        for spec in args.manifest:
            label, env_name = spec.split('=', 1)
            raw = os.environ.get(env_name, '')
            if not raw:
                continue
            manifest = parse_manifest(raw, label)
            outputs[f'{label}_artifact_id'] = lookup_artifact_id(
                manifest, args.coord, label
            )
        write_github_output(args.github_output, outputs)
        return

    if args.command == 'verify':
        manifest = parse_manifest(read_env_required(args.manifest_env), args.label)
        verify_directory(manifest, args.coord, args.dir, args.label)
        return

    if args.command in {'release-ids', 'verify-release'}:
        matrix = json.loads(read_env_required(args.matrix_env))
        manifests = [
            (env_name, parse_manifest(read_env_required(env_name), env_name))
            for env_name in args.manifest_env
        ]
        if args.command == 'release-ids':
            ids, _ = collect_release_expectations(matrix, manifests)
            write_github_output(args.github_output, {'artifact_ids': ','.join(ids)})
        else:
            verify_release_directory(matrix, manifests, args.dir)


if __name__ == '__main__':
    main()
