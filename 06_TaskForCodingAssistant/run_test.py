import subprocess, sys, os

test_files = [
    'array_api_tests/test_constants.py',
    'array_api_tests/test_has_names.py',
    'array_api_tests/test_array_object.py',
    'array_api_tests/test_creation_functions.py',
    'array_api_tests/test_data_type_functions.py',
    'array_api_tests/test_manipulation_functions.py',
    'array_api_tests/test_searching_functions.py',
    'array_api_tests/test_sorting_functions.py',
    'array_api_tests/test_set_functions.py',
    'array_api_tests/test_statistical_functions.py',
    'array_api_tests/test_utility_functions.py',
    'array_api_tests/test_indexing_functions.py',
    'array_api_tests/test_operators_and_elementwise_functions.py',
    'array_api_tests/test_linalg.py',
    'array_api_tests/test_signatures.py',
    'array_api_tests/test_special_cases.py',
]

total_passed = 0
total_failed = 0
total_skipped = 0
total_errors = 0

for tf in test_files:
    # For linalg, only run our implemented functions
    extra_args = []
    if tf == 'array_api_tests/test_linalg.py':
        extra_args = ['-k', 'test_matmul or test_linalg_matmul or test_matrix_transpose or test_linalg_matrix_transpose or test_tensordot or test_linalg_tensordot or test_vecdot or test_linalg_vecdot or test_vecdot_conj']
    
    r = subprocess.run(
        [sys.executable, '-m', 'pytest', tf] + extra_args +
        ['--tb=no', '-q', '--no-header', '-W', 'ignore'],
        capture_output=True, text=True, timeout=300,
        env={**os.environ, 'ARRAY_API_TESTS_MODULE': 'multi_prec_array'}
    )
    # Parse last line for results
    lines = r.stdout.strip().split('\n')
    last = lines[-1] if lines else ''
    
    import re
    passed = int(m.group(1)) if (m := re.search(r'(\d+) passed', last)) else 0
    failed = int(m.group(1)) if (m := re.search(r'(\d+) failed', last)) else 0
    skipped = int(m.group(1)) if (m := re.search(r'(\d+) skipped', last)) else 0
    errors = int(m.group(1)) if (m := re.search(r'(\d+) error', last)) else 0
    
    total_passed += passed
    total_failed += failed
    total_skipped += skipped
    total_errors += errors
    
    status = "PASS" if failed == 0 and errors == 0 else "FAIL"
    name = tf.split('/')[-1]
    print(f"{status} {name}: {passed} passed, {failed} failed, {skipped} skipped")

print(f"\n=== TOTAL: {total_passed} passed, {total_failed} failed, {total_skipped} skipped, {total_errors} errors ===")
