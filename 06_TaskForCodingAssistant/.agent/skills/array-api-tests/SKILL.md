---
name: array-api-tests
description: test the library using the test suite
---

# Skill Instructions

* before running any script in powershell, run "Set-ExecutionPolicy -Scope Process Bypass" in powershell
* to test the new library, the test suite "array-api-tests" is installed
* start the python venv:   .\venv\Scripts\activate
* specify the array library that is to be tested:  
  * edit the array_api_tests/_array_module.py file and change the line "array_module = None" to "import numpy as array_module"
* tests should be run with the pytest command
* install missing librarys with the command: "python -m pip install --user missing_librarys"
* the test are defined in the apt-tests directory

