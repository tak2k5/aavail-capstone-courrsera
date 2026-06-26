"""
run_tests.py  –  Chạy TOÀN BỘ unit tests chỉ bằng 1 lệnh
===========================================================
Sử dụng:
    python run_tests.py

Bao gồm:
    tests/app_test.py   → kiểm tra Flask API
    tests/model_test.py → kiểm tra các mô hình dự báo
    tests/log_test.py   → kiểm tra hệ thống ghi log
"""

import os
import sys
import time
import unittest

# Đảm bảo Python tìm thấy thư mục gốc project
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print()
print("╔══════════════════════════════════════════════════════╗")
print("║         AAVAIL — Chạy toàn bộ Unit Tests            ║")
print("║         IBM AI Enterprise Workflow Capstone          ║")
print("╚══════════════════════════════════════════════════════╝")
print()

# Danh sách các module test cần chạy
TEST_MODULES = [
    "tests.app_test",
    "tests.model_test",
    "tests.log_test",
]

# Nạp tất cả test vào một suite duy nhất
loader = unittest.TestLoader()
suite  = unittest.TestSuite()

print("Đang nạp các file test...")
for module_name in TEST_MODULES:
    try:
        tests = loader.loadTestsFromName(module_name)
        count = tests.countTestCases()
        print(f"  ✓  {module_name:<30}  ({count} tests)")
        suite.addTests(tests)
    except Exception as e:
        print(f"  ✗  {module_name:<30}  LỖI: {e}")
        sys.exit(1)

total = suite.countTestCases()
print()
print(f"  Tổng số tests: {total}")
print("─" * 56)
print()

# Chạy
t0     = time.time()
runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout,
                                  failfast=False, buffer=False)
result = runner.run(suite)
elapsed = time.time() - t0

# In tóm tắt
passed  = result.testsRun - len(result.failures) - len(result.errors)
print()
print("═" * 56)
print(f"  Chạy xong trong {elapsed:.1f} giây")
print(f"  Tổng:    {result.testsRun}")
print(f"  Đạt:     {passed}")
print(f"  Thất bại:{len(result.failures)}")
print(f"  Lỗi:     {len(result.errors)}")
print("═" * 56)

if result.wasSuccessful():
    print("  ✅  TẤT CẢ TESTS ĐỀU ĐẠT")
    sys.exit(0)
else:
    print("  ❌  CÓ TEST THẤT BẠI")
    sys.exit(1)
