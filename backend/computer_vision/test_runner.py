"""
Test runner for computer vision module.
Can be run without installing opencv-python for basic tests.
"""

import sys
import unittest

# Try to import and run tests
try:
    # Import the test module
    from . import tests
    
    # Create a test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(tests.TestPostureFeatureCalculations))
    suite.addTests(loader.loadTestsFromTestCase(tests.TestPostureClassification))
    suite.addTests(loader.loadTestsFromTestCase(tests.TestDataStructures))
    suite.addTests(loader.loadTestsFromTestCase(tests.TestClassifierConfiguration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Exit with appropriate code
    sys.exit(0 if result.wasSuccessful() else 1)
    
except ImportError as e:
    print(f"ERROR: Could not import test module: {e}")
    print("Please ensure all dependencies are installed: pip install -r backend/requirements.txt")
    sys.exit(1)
except Exception as e:
    print(f"ERROR: {e}")
    sys.exit(1)


if __name__ == "__main__":
    pass
