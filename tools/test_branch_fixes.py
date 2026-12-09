#!/usr/bin/env python

import json
import os
import re
import runpy
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

ROOT = Path(__file__).parents[1]
TOOLS = ROOT / 'tools'
sys.path.insert(0, str(TOOLS))

import artifact_manifest  # noqa: E402
import build_recipe  # noqa: E402
import check_vendored_runtime  # noqa: E402
import nix_update_bundle  # noqa: E402
import package_set_plan  # noqa: E402
import verify_package_set  # noqa: E402
import write_build_info  # noqa: E402
from store_info import Build  # noqa: E402

RECIPE = f'sha256:{"a" * 64}'
OLD_RECIPE = f'sha256:{"b" * 64}'


class TestBuildIdentity(unittest.TestCase):
    def build(self, recipe=RECIPE, mkl='2026.1.0'):
        return Build(
            {
                'name': 'numpy',
                'version': '2.5.2',
                'python': 'cp312',
                'os': 'Linux',
                'mkl': mkl,
                'recipe': recipe,
            }
        )

    def test_matching_recipe_skips_build(self):
        store = {
            'numpy-2.5.2-cp312-linux': {
                'mkl': '2026.1.0',
                'recipe': RECIPE,
            }
        }

        self.assertTrue(self.build().exclude(store))

    def test_changed_recipe_rebuilds(self):
        store = {
            'numpy-2.5.2-cp312-linux': {
                'mkl': '2026.1.0',
                'recipe': OLD_RECIPE,
            }
        }

        self.assertFalse(self.build().exclude(store))

    def test_legacy_store_entry_rebuilds(self):
        store = {'numpy-2.5.2-cp312-linux': {'mkl': '2026.1.0'}}

        self.assertFalse(self.build().exclude(store))

    def test_missing_recipe_fails_closed(self):
        store = {'numpy-2.5.2-cp312-linux': {'mkl': '2026.1.0'}}

        self.assertFalse(self.build(recipe=None).exclude(store))

    def test_empty_and_malformed_recipes_fail_closed(self):
        store = {'numpy-2.5.2-cp312-linux': {'mkl': '2026.1.0', 'recipe': RECIPE}}

        self.assertFalse(self.build(recipe='').exclude(store))
        self.assertFalse(self.build(recipe='sha256:not-a-digest').exclude(store))

    def test_unknown_mkl_with_mkl_check_rebuilds(self):
        store = {'numpy-2.5.2-cp312-linux': {'mkl': '2026.1.0', 'recipe': RECIPE}}

        self.assertFalse(self.build(mkl=None).exclude(store, check_mkl=True))

    def test_force_bypasses_matching_store(self):
        fetch_matrix = runpy.run_path(str(TOOLS / 'fetch_matrix2'))
        matrix = fetch_matrix['FetchBuildMatrix'].__new__(
            fetch_matrix['FetchBuildMatrix']
        )
        matrix.config = SimpleNamespace(force_build=True)

        self.assertFalse(matrix.exclude('cp312', ('ubuntu-latest', None)))

    def test_merge_requires_and_persists_recipe(self):
        store = {}
        self.build().merge_with(store)
        self.assertEqual(
            store['numpy-2.5.2-cp312-linux'],
            {'mkl': '2026.1.0', 'recipe': RECIPE},
        )

        with self.assertRaisesRegex(ValueError, 'missing its recipe digest'):
            self.build(recipe=None).merge_with(store)
        with self.assertRaisesRegex(ValueError, 'invalid recipe digest'):
            self.build(recipe='').merge_with(store)

    def test_digest_is_deterministic_and_package_specific(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            recipe_files = {
                *build_recipe.COMMON_FILES,
                *(
                    path
                    for files in build_recipe.PACKAGE_FILES.values()
                    for path in files
                ),
            }
            for relative in recipe_files:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(relative)

            before = {
                package: build_recipe.recipe_hash(package, root)
                for package in build_recipe.PACKAGE_FILES
            }
            (root / 'patches/numpy/init_mkl.patch').write_text('changed')
            after = {
                package: build_recipe.recipe_hash(package, root)
                for package in build_recipe.PACKAGE_FILES
            }

        self.assertRegex(before['numpy'], r'^sha256:[0-9a-f]{64}$')
        self.assertNotEqual(before['numpy'], after['numpy'])
        self.assertEqual(before['mkl-service'], after['mkl-service'])
        self.assertEqual(before['scipy'], after['scipy'])

    def test_build_information_writer_records_current_recipe(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / 'build.json'
            build = write_build_info.write_build_info(
                {
                    'name': 'numpy',
                    'version': '2.5.2',
                    'python': 'cp312',
                    'os': 'Linux',
                    'mkl': '2026.1.0',
                },
                output,
            )

            self.assertEqual(json.loads(output.read_text()), build)
            self.assertRegex(build['recipe'], r'^sha256:[0-9a-f]{64}$')


class TestReleaseTagGuard(unittest.TestCase):
    def setUp(self):
        self.fetch_matrix = runpy.run_path(str(TOOLS / 'fetch_matrix2'))

    def parse(self, tag):
        cls = self.fetch_matrix['FetchPackageData']
        instance = cls.__new__(cls)
        return instance.parse_release_tag({'tag_name': tag, 'prerelease': False})

    def test_plain_release_tag_is_accepted(self):
        self.assertEqual(self.parse('2.5.3'), ('2.5.3', '2.5.3'))

    def test_tag_with_trailing_newline_is_refused(self):
        with self.assertRaisesRegex(
            self.fetch_matrix['FetchPackageDataError'], 'Refusing unsafe release tag'
        ):
            self.parse('2.5.3\n')

    def test_free_threaded_python_uses_the_same_version_requirement(self):
        cls = self.fetch_matrix['FetchPackageData']
        package = cls.__new__(cls)
        package.config = SimpleNamespace(
            python_versions=['3.12', '3.13', '3.15', '3.15t']
        )
        package.package_data = {'requires_python': '>=3.13,<3.16'}

        self.assertEqual(package.fetch_python_versions(), ['cp313', 'cp315', 'cp315t'])

        package.config.python_versions = ['3.15t\n']
        with self.assertRaisesRegex(
            self.fetch_matrix['FetchPackageDataError'], 'Invalid python version'
        ):
            package.fetch_python_versions()


class TestWorkflowContracts(unittest.TestCase):
    def workflow(self, name):
        return (ROOT / '.github/workflows' / name).read_text()

    def test_workflows_are_valid_yaml(self):
        for path in sorted((ROOT / '.github/workflows').glob('*.yml')):
            with self.subTest(path=path.name):
                self.assertIsInstance(yaml.safe_load(path.read_text()), dict)

    def test_pages_url_uses_current_repository_context(self):
        for name in ('links.yml', 'package_set.yml'):
            with self.subTest(workflow=name):
                workflow = self.workflow(name)
                self.assertIn('${{ github.repository_owner }}.github.io', workflow)
                self.assertIn('${{ github.event.repository.name }}', workflow)

    def test_wheel_build_and_verification_do_not_use_pages(self):
        for name in ('wheels.yml', 'verify_package_set.yml'):
            with self.subTest(workflow=name):
                workflow = self.workflow(name)
                self.assertNotIn('PAGES_URL', workflow)
                self.assertNotIn('.github.io', workflow)

    def test_publication_is_owned_after_exact_set_verification(self):
        orchestrator = self.workflow('build_wheels.yml')
        coordinator = self.workflow('package_set.yml')
        reusable = self.workflow('wheels.yml')
        verifier = self.workflow('verify_package_set.yml')

        self.assertIn('uses: ./.github/workflows/package_set.yml', orchestrator)
        self.assertIn('pull_request:', orchestrator)
        self.assertNotIn('\n  release:', reusable)
        self.assertIn('uses: ./.github/workflows/verify_package_set.yml', coordinator)
        release = coordinator.index('\n  release:')
        verify = coordinator.index('\n  verify-package-set:')
        self.assertGreater(release, verify)
        self.assertIn(
            'needs: [plan, mkl-service, numpy, scipy, verify-package-set]',
            coordinator,
        )
        self.assertNotIn('pattern:', coordinator)
        self.assertIn('artifact-ids:', coordinator)
        self.assertIn('tools/artifact_manifest.py verify-release', coordinator)
        self.assertIn("github.ref == 'refs/heads/main'", coordinator)
        self.assertIn('Expected one mkl-service wheel', verifier)
        self.assertIn('Expected one NumPy wheel', verifier)
        self.assertIn('Expected one SciPy wheel', verifier)
        self.assertIn('artifact-ids:', verifier)
        self.assertIn('tools/artifact_manifest.py verify', verifier)
        self.assertIn('tools/verify_package_set.py', verifier)

    def test_numpy_version_input_reaches_the_plan(self):
        orchestrator = yaml.safe_load(self.workflow('build_wheels.yml'))
        coordinator = yaml.safe_load(self.workflow('package_set.yml'))

        dispatch = orchestrator[True]['workflow_dispatch']['inputs']['numpy-version']
        self.assertEqual(dispatch['default'], '')
        for job in ('verify', 'publish'):
            self.assertEqual(
                orchestrator['jobs'][job]['with']['numpy-version'],
                '${{ inputs.numpy-version }}',
            )
        self.assertEqual(
            coordinator[True]['workflow_call']['inputs']['numpy-version']['default'], ''
        )
        plan = coordinator['jobs']['plan']['steps'][-1]
        self.assertEqual(plan['env']['NUMPY_VERSION'], '${{ inputs.numpy-version }}')
        self.assertIn('version_args+=(--version "$NUMPY_VERSION")', plan['run'])
        self.assertIn('"${version_args[@]}" "${python_args[@]}"', plan['run'])

    def test_every_force_workflow_routes_through_package_set(self):
        for name in ('force_mkl_service.yml', 'force_numpy.yml', 'force_scipy.yml'):
            with self.subTest(workflow=name):
                workflow = self.workflow(name)
                self.assertIn('uses: ./.github/workflows/package_set.yml', workflow)
                self.assertIn('force-build: true', workflow)

        force_all = self.workflow('force_all.yml')
        self.assertIn('uses: ./.github/workflows/package_set.yml', force_all)
        self.assertEqual(force_all.count('force-build: true'), 2)

    def test_package_set_callers_allow_nested_publication_permissions(self):
        for name in (
            'build_wheels.yml',
            'force_all.yml',
            'force_mkl_service.yml',
            'force_numpy.yml',
            'force_scipy.yml',
        ):
            workflow = yaml.safe_load(self.workflow(name))
            for job_name, job in workflow['jobs'].items():
                if job.get('uses') != './.github/workflows/package_set.yml':
                    continue
                with self.subTest(workflow=name, job=job_name):
                    self.assertEqual(job['permissions']['contents'], 'write')

        coordinator = yaml.safe_load(self.workflow('package_set.yml'))
        for job_name in (
            'preflight',
            'plan',
            'mkl-service',
            'numpy',
            'scipy',
            'verify-package-set',
        ):
            with self.subTest(coordinator_job=job_name):
                self.assertEqual(
                    coordinator['jobs'][job_name]['permissions']['contents'], 'read'
                )
        for job_name in ('links', 'release'):
            with self.subTest(coordinator_job=job_name):
                self.assertEqual(
                    coordinator['jobs'][job_name]['permissions']['contents'], 'write'
                )

    def test_dependency_artifacts_are_mandatory_and_no_published_repo_fallback(self):
        workflow = self.workflow('wheels.yml')

        self.assertNotIn('continue-on-error', workflow)
        self.assertNotIn('nullglob', workflow)
        self.assertIn('Expected one same-run mkl-service wheel', workflow)
        self.assertIn('Expected one same-run NumPy wheel', workflow)
        self.assertIn(
            'versions-${PACKAGE_NAME}-${PYTHON_TAG}-${RUNNER_OS}.json', workflow
        )

    def test_build_information_does_not_depend_on_runner_jq(self):
        workflow = self.workflow('wheels.yml')

        self.assertNotIn('jq -n', workflow)
        self.assertIn('tools/write_build_info.py', workflow)

    def test_tests_do_not_hot_copy_source_into_installed_package(self):
        workflow = self.workflow('wheels.yml')

        self.assertNotIn(
            'helper=$(python tools/get_file_in_pkg _init_helper.py', workflow
        )
        self.assertIn('dependency-wheelhouse/mkl-service', workflow)
        self.assertIn('dependency-wheelhouse/numpy', workflow)

    def test_numpy_runs_full_upstream_suite_after_ilp64_assertions(self):
        tests = (TOOLS / 'numpy_tests.py').read_text()

        self.assertNotIn('assert HAS_LAPACK64', tests)
        self.assertIn('HAS_LAPACK64 is expect_ilp64', tests)
        self.assertNotIn('add_dll_directory', tests)
        self.assertIn("label='full'", tests)
        self.assertIn("'--timeout=1800'", tests)
        self.assertNotIn("'-k'", tests)

    def test_scipy_linux_runner_preserves_result_before_native_teardown(self):
        finish = runpy.run_path(str(TOOLS / 'scipy_tests.py'))['finish_test_process']

        for passed, expected_status in ((True, 0), (False, 1)):
            with (
                self.subTest(passed=passed),
                patch.object(sys, 'stdout', Mock()) as stdout,
                patch.object(sys, 'stderr', Mock()) as stderr,
                patch.object(os, '_exit') as immediate_exit,
            ):
                finish(passed, 'Linux')

                stdout.flush.assert_called_once_with()
                stderr.flush.assert_called_once_with()
                immediate_exit.assert_called_once_with(expected_status)

        with self.assertRaises(SystemExit) as exited:
            finish(False, 'Windows')
        self.assertEqual(exited.exception.code, True)

    def test_nix_pins_resolve_fork_packages_from_fork_releases(self):
        pins = (ROOT / 'nix/wheels.nix').read_text()
        updater = (TOOLS / 'update-nix-wheels').read_text()
        workflow = self.workflow('nix_flakes.yml')

        self.assertIn("'https://michael-denyer.github.io/numpy-mkl'", updater)
        self.assertIn(
            "'https://github.com/michael-denyer/numpy-mkl/releases/download/'",
            updater,
        )
        self.assertIn('did not resolve the complete fork package set', updater)
        self.assertIn('resolved repo package(s) outside this fork', updater)
        self.assertIn("github.repository == 'michael-denyer/numpy-mkl'", workflow)
        self.assertIn("github.event.workflow_run.conclusion == 'success'", workflow)
        self.assertIn("github.event.workflow_run.head_branch == 'main'", workflow)
        self.assertIn('- Rebuild mkl-service matched set', workflow)
        self.assertIn('- Rebuild NumPy matched set', workflow)
        self.assertIn('- Rebuild SciPy matched set', workflow)

        targets = yaml.safe_load((ROOT / 'ci-targets.yaml').read_text())
        pinned = re.findall(r'^  "(\d+\.\d+t?)" = \{', pins, flags=re.MULTILINE)
        self.assertTrue(pinned)
        self.assertEqual(
            pinned,
            [v for v in targets['defaults']['python_versions'] if v in pinned],
        )
        fork = 'https://github.com/michael-denyer/numpy-mkl/releases/download/'
        for package in ('numpy', 'scipy', 'mkl-service'):
            urls = re.findall(
                rf'^    "?{package}"? = \{{\n      version = "[^"]+";\n      url = "([^"]+)";',
                pins,
                flags=re.MULTILINE,
            )
            self.assertEqual(len(urls), len(pinned), package)
            for url in urls:
                self.assertTrue(url.startswith(fork), url)

    def test_regression_suite_is_wired_into_preflight(self):
        coordinator = self.workflow('package_set.yml')

        self.assertIn('tools/test_branch_fixes.py', coordinator)
        self.assertIn('ruff==0.14.6 format --check', coordinator)

    def test_skipped_links_cannot_skip_package_set_verification(self):
        coordinator = yaml.safe_load(self.workflow('package_set.yml'))

        self.assertEqual(
            coordinator['jobs']['plan']['outputs']['has_builds'],
            '${{ steps.plan.outputs.has_builds }}',
        )
        for job_name in (
            'mkl-service',
            'numpy',
            'scipy',
            'verify-package-set',
            'release',
        ):
            condition = coordinator['jobs'][job_name]['if']
            with self.subTest(job=job_name):
                self.assertIn('always()', condition)
                self.assertIn("needs.plan.result == 'success'", condition)
                self.assertIn("needs.plan.outputs.has_builds == 'true'", condition)

    def test_scipy_license_and_locked_pkgconf_are_preserved(self):
        workflow = self.workflow('wheels.yml')

        self.assertIn('cat LICENSES_bundled.txt >>LICENSE.txt', workflow)
        self.assertNotIn('choco install', workflow)
        self.assertIn('pkgconf.get_executable()', workflow)

    def test_recipe_includes_package_set_certification_inputs(self):
        required = {
            '.github/workflows/package_set.yml',
            '.github/workflows/verify_package_set.yml',
            'tools/package_set_plan.py',
            'tools/verify_package_set.py',
        }

        self.assertTrue(required.issubset(build_recipe.COMMON_FILES))

    def test_platform_policy_is_carried_by_matrix(self):
        config = yaml.safe_load((ROOT / 'ci-targets.yaml').read_text())

        for runner in config['defaults']['runners']:
            self.assertIsInstance(runner, dict)
            self.assertIn(runner['os'], {'Linux', 'Windows'})
            self.assertTrue(runner['numpy_ilp64'])
            self.assertIn('scipy_ilp64', runner)

    def test_platform_policy_rejects_unknown_os(self):
        fetch_matrix = runpy.run_path(str(TOOLS / 'fetch_matrix2'))
        config = yaml.safe_load((ROOT / 'ci-targets.yaml').read_text())
        config['defaults']['runners'][0]['os'] = 'Plan9'
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / 'targets.yaml'
            path.write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(ValueError, 'Unknown runner policy OS'):
                fetch_matrix['Config']('numpy', path)

    def test_operational_paths_do_not_point_to_upstream_fork(self):
        paths = (
            ROOT / '.github',
            ROOT / 'benchmarks',
            ROOT / 'tools',
            ROOT / 'templates',
        )
        matches = []
        for path in paths:
            for file in path.rglob('*'):
                if (
                    file.is_file()
                    and file.resolve() != Path(__file__).resolve()
                    and '__pycache__' not in file.parts
                    and 'urob' in file.read_text(errors='ignore')
                ):
                    matches.extend([file.relative_to(ROOT).as_posix()])

        self.assertEqual(matches, [])


class TestPackageSetIdentity(unittest.TestCase):
    def test_reads_distribution_identity_from_wheel_metadata(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            wheel = Path(temporary_directory) / 'mkl_service-2.8.0-cp312-none-any.whl'
            with zipfile.ZipFile(wheel, 'w') as archive:
                archive.writestr(
                    'mkl_service-2.8.0.dist-info/METADATA',
                    'Metadata-Version: 2.1\nName: mkl-service\nVersion: 2.8.0\n',
                )

            identity = verify_package_set.WheelIdentity.read('mkl-service', wheel)

        self.assertEqual(identity.distribution, 'mkl-service')
        self.assertEqual(identity.version, '2.8.0')


class TestVendoredRuntimeCheck(unittest.TestCase):
    @staticmethod
    def wheel(directory, *names):
        wheel = Path(directory) / 'numpy-2.5.3-cp312-cp312-manylinux_2_28_x86_64.whl'
        with zipfile.ZipFile(wheel, 'w') as archive:
            archive.writestr('numpy-2.5.3.dist-info/METADATA', 'Name: numpy\n')
            for name in names:
                archive.writestr(name, b'')
        return wheel

    def test_vendored_openmp_and_mkl_are_reported(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            wheel = self.wheel(
                temporary_directory,
                'numpy.libs/libiomp5-19cd02fb.so',
                'numpy.libs/libmkl_core-4dbf719a.so.3',
                'numpy.libs/libtbbmalloc-1a2b3c4d.so.2',
                'numpy.libs/libgfortran-040039e1.so.5.0.0',
                'numpy/_core/_multiarray_umath.cpython-312-x86_64-linux-gnu.so',
            )
            self.assertEqual(
                check_vendored_runtime.vendored_runtime_libraries(wheel),
                [
                    'numpy.libs/libiomp5-19cd02fb.so',
                    'numpy.libs/libmkl_core-4dbf719a.so.3',
                    'numpy.libs/libtbbmalloc-1a2b3c4d.so.2',
                ],
            )

    def test_windows_runtime_dlls_are_reported(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            wheel = self.wheel(
                temporary_directory,
                'numpy.libs/mkl_rt.3.dll',
                'numpy.libs/libiomp5md.dll',
                'numpy.libs/msvcp140.dll',
            )
            self.assertEqual(
                check_vendored_runtime.vendored_runtime_libraries(wheel),
                ['numpy.libs/mkl_rt.3.dll', 'numpy.libs/libiomp5md.dll'],
            )

    def test_clean_wheel_passes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            wheel = self.wheel(
                temporary_directory,
                'numpy.libs/libgfortran-040039e1.so.5.0.0',
                'numpy/_core/_multiarray_umath.cpython-312-x86_64-linux-gnu.so',
            )
            self.assertEqual(
                check_vendored_runtime.vendored_runtime_libraries(wheel), []
            )

    def test_check_runs_after_both_repair_steps(self):
        workflow = yaml.safe_load((ROOT / '.github/workflows/wheels.yml').read_text())
        names = [step['name'] for step in workflow['jobs']['build']['steps']]
        check = names.index('Check vendored runtime libraries')
        self.assertGreater(check, names.index('Repair wheel (Linux)'))
        self.assertGreater(check, names.index('Repair wheel (Windows)'))
        self.assertLess(check, names.index('Archive'))
        self.assertNotIn('Run tests', names)
        test_names = [step['name'] for step in workflow['jobs']['test']['steps']]
        self.assertIn('Run tests', test_names)
        step = workflow['jobs']['build']['steps'][check]
        self.assertNotIn('if', step)
        self.assertIn('tools/check_vendored_runtime.py wheelhouse/*.whl', step['run'])
        self.assertIn('tools/check_vendored_runtime.py', build_recipe.COMMON_FILES)

    def test_linux_repair_excludes_mkl_and_openmp_runtimes(self):
        workflow = yaml.safe_load((ROOT / '.github/workflows/wheels.yml').read_text())
        steps = {s['name']: s for s in workflow['jobs']['build']['steps']}
        repair = steps['Repair wheel (Linux)']['run']
        self.assertIn("--exclude 'libmkl*'", repair)
        self.assertIn("--exclude 'libiomp5*'", repair)


class TestDistributorInitPatches(unittest.TestCase):
    def test_missing_mkl_service_is_an_import_error_not_a_warning(self):
        for package in ('numpy', 'scipy'):
            with self.subTest(package=package):
                patch_text = (ROOT / 'patches' / package / 'init_mkl.patch').read_text()
                self.assertIn('+    import mkl\n', patch_text)
                self.assertIn('+except ModuleNotFoundError as e:\n', patch_text)
                self.assertIn('+    raise ImportError(\n', patch_text)
                self.assertIn('+    ) from e\n', patch_text)
                self.assertNotIn('warnings.warn', patch_text)
                self.assertIn('https://michael-denyer.github.io/numpy-mkl', patch_text)

    @staticmethod
    def run_added_lines(package, import_error):
        patch_text = (ROOT / 'patches' / package / 'init_mkl.patch').read_text()
        added = ''.join(
            line[1:]
            for line in patch_text.splitlines(keepends=True)
            if line.startswith('+') and not line.startswith('+++')
        )
        with patch('builtins.__import__', side_effect=import_error):
            exec(added, {})

    def test_missing_mkl_service_points_at_the_index(self):
        for package in ('numpy', 'scipy'):
            with self.subTest(package=package):
                with self.assertRaises(ImportError) as raised:
                    self.run_added_lines(
                        package,
                        ModuleNotFoundError("No module named 'mkl'", name='mkl'),
                    )
                self.assertIn(
                    "install 'mkl' (which pulls in 'intel-openmp') and 'mkl-service'",
                    str(raised.exception),
                )

    def test_installed_mkl_service_import_error_keeps_its_message(self):
        # CPython raises this when an isolated subinterpreter imports mkl-service.
        message = 'module _mklinit does not support loading in subinterpreters'
        for package in ('numpy', 'scipy'):
            with self.subTest(package=package):
                with self.assertRaises(ImportError) as raised:
                    self.run_added_lines(package, ImportError(message))
                self.assertEqual(str(raised.exception), message)


class TestPackageSetPlan(unittest.TestCase):
    @staticmethod
    def package(name, full_versions, stale_versions=()):
        def matrix(versions):
            include = [
                {
                    'runner': 'ubuntu-latest',
                    'python_version': version,
                    'container': 'manylinux',
                    'os': 'Linux',
                    'numpy_ilp64': True,
                    'scipy_ilp64': True,
                }
                for version in versions
            ]
            return {'include': include} if include else None

        return {
            'name': name,
            'version': '1.0',
            'tag': 'v1.0',
            'matrix': matrix(stale_versions),
            'full_matrix': matrix(full_versions),
        }

    def test_uses_common_coordinates_not_scipy_matrix(self):
        plan = package_set_plan.build_plan(
            {
                'mkl-service': self.package(
                    'mkl-service', ('cp311', 'cp312', 'cp313'), ('cp311',)
                ),
                'numpy': self.package('numpy', ('cp312', 'cp313'), ('cp312',)),
                'scipy': self.package('scipy', ('cp312', 'cp313'), ('cp313',)),
            }
        )

        self.assertEqual(
            [entry['python_version'] for entry in plan['matrix']['include']],
            ['cp312', 'cp313'],
        )

    def test_fully_cached_set_is_noop(self):
        packages = {
            name: self.package(name, ('cp312',))
            for name in ('mkl-service', 'numpy', 'scipy')
        }

        self.assertIsNone(package_set_plan.build_plan(packages)['matrix'])

    def test_force_rebuilds_full_common_set(self):
        packages = {
            name: self.package(name, ('cp312', 'cp313'))
            for name in ('mkl-service', 'numpy', 'scipy')
        }

        plan = package_set_plan.build_plan(packages, force=True)

        self.assertEqual(len(plan['matrix']['include']), 2)


class TestNixResolutionBoundary(unittest.TestCase):
    @staticmethod
    def package(name, url):
        return {
            'name': name,
            'version': '1.0',
            'wheels': [
                {
                    'url': url,
                    'hashes': {'sha256': '00' * 32},
                }
            ],
        }

    def fetch_wheels(self, packages):
        updater = runpy.run_path(str(TOOLS / 'update-nix-wheels'))
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        resolution = updater['Resolution'](
            '3.12', Path(temporary_directory.name), 'https://index.example'
        )

        def write_lock(args):
            lock = Path(args[-1])
            lock.write_text('lock')
            return ''

        resolution.run = write_lock
        with patch.object(
            updater['tomllib'], 'loads', return_value={'packages': packages}
        ):
            return resolution.fetch_wheels(), updater['ResolutionError']

    def test_rejects_incomplete_fork_package_set(self):
        with self.assertRaisesRegex(Exception, 'complete fork package set'):
            self.fetch_wheels([])

    def test_rejects_repo_package_from_another_release_owner(self):
        fork = 'https://github.com/michael-denyer/numpy-mkl/releases/download/1/'
        packages = [
            self.package('mkl-service', fork + 'mkl_service.whl'),
            self.package(
                'numpy', 'https://github.com/other/repo/releases/download/numpy.whl'
            ),
            self.package('scipy', fork + 'scipy.whl'),
        ]

        with self.assertRaisesRegex(Exception, 'outside this fork'):
            self.fetch_wheels(packages)


class TestSecurityHardening(unittest.TestCase):
    def test_manylinux_container_is_digest_pinned_and_parsed(self):
        fetch_matrix = runpy.run_path(str(TOOLS / 'fetch_matrix2'))
        config = fetch_matrix['Config']('numpy', ROOT / 'ci-targets.yaml')

        linux = [r for r in config.runners if r['os'] == 'Linux']
        self.assertEqual(len(linux), 1)
        self.assertRegex(
            linux[0]['container'],
            r'^quay\.io/pypa/manylinux_2_28_x86_64:[^@]+@sha256:[0-9a-f]{64}$',
        )
        self.assertNotEqual(linux[0]['runner'], 'ubuntu-latest')

    def test_wheel_archive_precedes_unpinned_test_installs(self):
        workflow = yaml.safe_load((ROOT / '.github/workflows/wheels.yml').read_text())
        build_steps = workflow['jobs']['build']['steps']
        build_names = [step['name'] for step in build_steps]

        check = build_names.index('Check vendored runtime libraries')
        store = build_names.index('Store build information')
        archive = build_names.index('Archive')
        self.assertLess(check, store)
        self.assertLess(store, archive)
        self.assertEqual(archive, len(build_names) - 1)
        self.assertNotIn('Run tests', build_names)

        record_job = workflow['jobs']['record']
        self.assertEqual(record_job['needs'], 'build')
        self.assertEqual(
            record_job['permissions'], {'contents': 'read', 'actions': 'read'}
        )

        test_job = workflow['jobs']['test']
        self.assertEqual(test_job['needs'], ['build', 'record'])
        self.assertEqual(test_job['permissions'], {'contents': 'read'})
        test_names = [step['name'] for step in test_job['steps']]
        self.assertLess(
            test_names.index('Verify downloaded wheel digests'),
            test_names.index('Run tests'),
        )
        for step in test_job['steps']:
            if str(step.get('uses', '')).startswith('actions/download-artifact@'):
                self.assertIn('artifact-ids', step['with'])
                self.assertNotIn('name', step['with'])
                self.assertEqual(step['with']['digest-mismatch'], 'error')

        show_step = next(
            step
            for step in build_steps
            if step['name'] == 'Show wheel dependencies (Windows)'
        )
        self.assertNotIn('uvx ', show_step['run'])
        self.assertIn('uv run --locked --only-group build-deps', show_step['run'])

    def test_nix_flakes_separates_capture_verify_and_publish(self):
        workflow = (ROOT / '.github/workflows/nix_flakes.yml').read_text()
        parsed = yaml.safe_load(workflow)

        self.assertNotIn('git add .', workflow)
        self.assertNotIn('git add -A', workflow)
        self.assertEqual(parsed['jobs']['update']['permissions'], {'contents': 'read'})
        self.assertEqual(parsed['jobs']['verify']['permissions'], {'contents': 'read'})
        self.assertEqual(
            parsed['jobs']['publish']['permissions'], {'contents': 'write'}
        )
        self.assertEqual(parsed['jobs']['verify']['needs'], 'update')
        self.assertEqual(parsed['jobs']['publish']['needs'], ['update', 'verify'])
        for job_name in ('verify', 'publish'):
            downloads = [
                step
                for step in parsed['jobs'][job_name]['steps']
                if str(step.get('uses', '')).startswith('actions/download-artifact@')
            ]
            self.assertEqual(len(downloads), 1, job_name)
            self.assertIn('artifact-ids', downloads[0]['with'])
            self.assertEqual(downloads[0]['with']['digest-mismatch'], 'error')

    def test_gitleaks_locks_policy_and_scans_merge_commits(self):
        workflow = (ROOT / '.github/workflows/gitleaks.yml').read_text()

        self.assertIn('--config "$config"', workflow)
        self.assertIn('--gitleaks-ignore-path "$ignore"', workflow)
        self.assertIn('--ignore-gitleaks-allow', workflow)
        self.assertIn(
            '--log-opts="--diff-merges=first-parent $BASE_SHA..HEAD"', workflow
        )
        self.assertIn(
            '--log-opts="--full-history --all --diff-merges=first-parent"', workflow
        )
        self.assertEqual(workflow.count('\n              .git'), 2)

    def test_dependency_review_checks_all_scopes_with_allowlist(self):
        parsed = yaml.safe_load(
            (ROOT / '.github/workflows/dependency-review.yml').read_text()
        )
        step = parsed['jobs']['dependency-review']['steps'][0]
        self.assertEqual(
            step['with']['fail-on-scopes'], 'runtime, development, unknown'
        )
        self.assertNotIn('deny-licenses', step['with'])
        self.assertIn('MIT', step['with']['allow-licenses'])
        self.assertIn('Apache-2.0', step['with']['allow-licenses'])
        self.assertIn('Zlib', step['with']['allow-licenses'])

    def test_zizmor_locks_config_and_enables_strict_collection(self):
        parsed = yaml.safe_load((ROOT / '.github/workflows/zizmor.yml').read_text())
        steps = parsed['jobs']['zizmor']['steps']
        zizmor_step = next(
            step
            for step in steps
            if str(step.get('uses', '')).startswith('zizmorcore/zizmor-action@')
        )
        self.assertIs(zizmor_step['with']['strict-collection'], True)
        self.assertEqual(zizmor_step['with']['config'], '${{ runner.temp }}/zizmor.yml')

    def test_update_nix_wheels_quotes_every_package_attribute_key(self):
        updater = runpy.run_path(str(TOOLS / 'update-nix-wheels'))
        reserved_and_regular = (
            'assert',
            'else',
            'if',
            'in',
            'inherit',
            'let',
            'mkl',
            'mkl-service',
            'or',
            'rec',
            'then',
            'with',
        )
        packages = {
            name: {
                'version': '1.0.0',
                'url': f'https://example.test/{name}.whl',
                'hash': 'sha256-abc=',
            }
            for name in reserved_and_regular
        }
        rendered = updater['Wheels'](
            {'3.12': (packages, {name: [] for name in packages})}
        ).render()
        for name in reserved_and_regular:
            with self.subTest(package=name):
                self.assertIn(f'    "{name}" = {{\n', rendered)
                self.assertNotIn(f'    {name} = {{\n', rendered)

    def test_artifact_manifest_records_and_verifies_exact_digests(self):
        matrix = {
            'include': [
                {'python_version': 'cp312', 'os': 'Linux'},
                {'python_version': 'cp312', 'os': 'Windows'},
            ]
        }
        digest = f'sha256:{"1" * 64}'
        api_artifacts = [
            {
                'id': 101,
                'name': 'numpy-cp312-Linux',
                'digest': digest,
                'expired': False,
            },
            {
                'id': 102,
                'name': 'numpy-cp312-Windows',
                'digest': digest,
                'expired': False,
            },
            {
                'id': 999,
                'name': 'numpy-cp312-Linux-evil',
                'digest': digest,
                'expired': False,
            },
        ]
        located = artifact_manifest.locate_artifacts('numpy', matrix, api_artifacts)
        self.assertEqual(located['cp312-Linux']['id'], 101)
        self.assertEqual(located['cp312-Windows']['id'], 102)

        with self.assertRaisesRegex(
            artifact_manifest.ManifestError, 'Expected exactly one active artifact'
        ):
            artifact_manifest.locate_artifacts(
                'numpy',
                matrix,
                [
                    *api_artifacts,
                    {'id': 103, 'name': 'numpy-cp312-Linux', 'digest': digest},
                ],
            )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            multi = root / 'multi'
            for coord, entry in located.items():
                subdir = multi / entry['name']
                subdir.mkdir(parents=True)
                (subdir / f'numpy-2.5.5-{coord}.whl').write_bytes(
                    f'whl-{coord}'.encode()
                )
                (subdir / f'versions-numpy-{coord}.json').write_text('{}')

            manifest = artifact_manifest.finalize_manifest('numpy', located, multi)
            artifact_manifest.verify_directory(
                manifest, 'cp312-Linux', multi / 'numpy-cp312-Linux', 'numpy'
            )

            # Single-coordinate downloads extract directly into the target directory.
            single_located = {'cp312-Linux': located['cp312-Linux']}
            single_dir = root / 'single'
            single_dir.mkdir()
            (single_dir / 'numpy-2.5.5-cp312-Linux.whl').write_bytes(b'whl-cp312-Linux')
            (single_dir / 'versions-numpy-cp312-Linux.json').write_text('{}')
            single_manifest = artifact_manifest.finalize_manifest(
                'numpy', single_located, single_dir
            )
            artifact_manifest.verify_directory(
                single_manifest, 'cp312-Linux', single_dir, 'numpy'
            )

            # Tampering with wheel bytes must fail verification.
            (single_dir / 'numpy-2.5.5-cp312-Linux.whl').write_bytes(b'tampered')
            with self.assertRaisesRegex(
                artifact_manifest.ManifestError, 'SHA-256 mismatch'
            ):
                artifact_manifest.verify_directory(
                    single_manifest, 'cp312-Linux', single_dir, 'numpy'
                )

            # Release directory verification rejects extra files and checks all hashes.
            release_dir = root / 'release'
            release_dir.mkdir()
            for coord, entry in manifest.items():
                (release_dir / entry['wheel']['name']).write_bytes(
                    f'whl-{coord}'.encode()
                )
                (release_dir / entry['metadata']['name']).write_text('{}')
            ids, _ = artifact_manifest.collect_release_expectations(
                matrix, [('NUMPY_ARTIFACTS', manifest)]
            )
            self.assertEqual(ids, ['101', '102'])
            artifact_manifest.verify_release_directory(
                matrix, [('NUMPY_ARTIFACTS', manifest)], release_dir
            )
            (release_dir / 'extra.whl').write_bytes(b'rogue')
            with self.assertRaisesRegex(
                artifact_manifest.ManifestError, 'do not match recorded manifests'
            ):
                artifact_manifest.verify_release_directory(
                    matrix, [('NUMPY_ARTIFACTS', manifest)], release_dir
                )

    def test_nix_update_bundle_captures_and_restores_only_managed_files(self):
        fp = 'a' * 64
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            src = root / 'src'
            dest = root / 'bundle'
            target = root / 'target'

            (src / 'nix/mkl').mkdir(parents=True)
            (src / 'templates/nix').mkdir(parents=True)
            (src / '.github/workflows').mkdir(parents=True)
            (src / 'flake.lock').write_text('{"lock": 2}\n')
            (src / 'nix/wheels.nix').write_text('{ "3.12" = {}; }\n')
            (src / 'nix/mkl/mkl.nix').write_text('{ }: {}\n')
            (src / 'templates/nix/flake.nix').write_text('{ }\n')
            (src / '.github/workflows/evil.yml').write_text('should-not-be-captured\n')

            captured = nix_update_bundle.capture_bundle(src, dest, fp, check_git=False)
            self.assertNotIn('.github/workflows/evil.yml', captured['manifest'])
            self.assertFalse((dest / '.github/workflows/evil.yml').exists())
            self.assertTrue(captured['needs_verify'])

            (target / 'nix/mkl').mkdir(parents=True)
            (target / 'nix/mkl/stale.nix').write_text('old\n')
            nix_update_bundle.apply_bundle(
                dest, target, captured['manifest'], fingerprint=fp
            )
            self.assertFalse((target / 'nix/mkl/stale.nix').exists())
            self.assertEqual((target / 'nix/.verified').read_text(), f'{fp}\n')
            self.assertEqual((target / 'flake.lock').read_text(), '{"lock": 2}\n')

            # Reject tampered bundle files and unmanaged paths.
            (dest / 'flake.lock').write_text('tampered\n')
            with self.assertRaisesRegex(
                nix_update_bundle.NixBundleError, 'SHA-256 mismatch'
            ):
                nix_update_bundle.apply_bundle(dest, target, captured['manifest'])

            with self.assertRaisesRegex(
                nix_update_bundle.NixBundleError, 'outside the managed Nix update set'
            ):
                nix_update_bundle.parse_manifest(
                    json.dumps(
                        {
                            **captured['manifest'],
                            '.github/workflows/evil.yml': '0' * 64,
                        }
                    )
                )

    def test_nix_flakes_blocks_fork_pr_workflow_runs(self):
        workflow = (ROOT / '.github/workflows/nix_flakes.yml').read_text()
        parsed = yaml.safe_load(workflow)

        self.assertIn('concurrency', parsed)
        self.assertIn("github.event.workflow_run.event != 'pull_request'", workflow)
        self.assertIn(
            'github.event.workflow_run.head_repository.full_name == github.repository',
            workflow,
        )

    def test_all_workflows_enforce_hardening_invariants(self):
        for path in sorted((ROOT / '.github/workflows').glob('*.yml')):
            workflow = yaml.safe_load(path.read_text())
            with self.subTest(workflow=path.name):
                self.assertIn('permissions', workflow)
                for job_name, job in workflow['jobs'].items():
                    if 'uses' in job:
                        continue
                    self.assertIn('timeout-minutes', job, job_name)
                    self.assertNotEqual(job.get('runs-on'), 'ubuntu-latest', job_name)
                    for step in job.get('steps', ()):
                        if str(step.get('uses', '')).startswith('actions/checkout@'):
                            self.assertIs(
                                step.get('with', {}).get('persist-credentials'),
                                False,
                                f'{path.name}:{job_name} checkout must disable persist-credentials',
                            )
                        if 'run' in step:
                            self.assertNotIn(
                                '${{',
                                step['run'],
                                f'{path.name}:{job_name} run step contains expression interpolation',
                            )

    def test_update_nix_wheels_escapes_nix_strings(self):
        updater = runpy.run_path(str(TOOLS / 'update-nix-wheels'))
        template = (ROOT / 'templates/dependency.nix').read_text()

        dep = updater['Dependency'].__new__(updater['Dependency'])
        dep.name = 'mkl'
        dep.dependencies = ['intel-openmp']
        dep.metadata = {
            'summary': 'Intel "MKL" \\ ${builtins.readFile /etc/passwd}\n@license@',
            'project_url': 'https://example.test/"${bad}"',
            'license': 'BSD "3-Clause"',
        }
        rendered = dep.render(template)

        self.assertIn(
            r'description = "Intel \"MKL\" \\ \${builtins.readFile /etc/passwd}\n@license@";',
            rendered,
        )
        self.assertIn(r'homepage = "https://example.test/\"\${bad}\"";', rendered)
        self.assertIn(r'license = "BSD \"3-Clause\"";', rendered)

        bad_dep = updater['Dependency'].__new__(updater['Dependency'])
        bad_dep.name = '../evil'
        bad_dep.dependencies = []
        bad_dep.metadata = {'summary': '', 'project_url': '', 'license': 'MIT'}
        with self.assertRaises(updater['ResolutionError']):
            bad_dep.render(template)

        wheels = updater['Wheels'](
            {
                '3.12': (
                    {
                        'mkl': {
                            'version': '1.0"${bad}',
                            'url': 'https://example.test/a\\"b.whl',
                            'hash': 'sha256-abc',
                        }
                    },
                    {'mkl': []},
                )
            }
        )
        rendered_wheels = wheels.render()
        self.assertIn(r'version = "1.0\"\${bad}";', rendered_wheels)
        self.assertIn(r'url = "https://example.test/a\\\"b.whl";', rendered_wheels)

    def test_make_index2_escapes_html_interpolations(self):
        make_index = runpy.run_path(
            str(TOOLS / 'make_index2'), init_globals={'old_wheels': {}, 'width': 40}
        )

        wheel = make_index['Wheel'](
            {
                'name': 'numpy-"<script>alert(1)</script>.whl',
                'browser_download_url': 'https://example.test/x" onclick="evil()',
                'size': 1024**2,
                'digest': 'sha256:abcdef0123',
                'created_at': '2026-12-09T00:00:00Z',
            }
        )
        rendered = str(wheel)
        self.assertNotIn('<script>', rendered)
        self.assertNotIn('onclick="evil()', rendered)
        self.assertIn('&lt;script&gt;', rendered)
        self.assertIn('&quot; onclick=&quot;evil()', rendered)

        with tempfile.TemporaryDirectory() as temporary_directory:
            index_path = Path(temporary_directory) / 'index.html'
            index_path.write_text(rendered + '\n')
            parsed = make_index['ParseIndex'](index_path).wheels

        self.assertIn('numpy-"<script>alert(1)</script>.whl', parsed)


if __name__ == '__main__':
    unittest.main()
