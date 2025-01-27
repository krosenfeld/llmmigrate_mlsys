#!/bin/bash

# save current directory
cwd=$(pwd)
echo "Current directory: $cwd"

## TARGET
rm -rf sandbox
mkdir sandbox
cp -r template/* sandbox

# change to sandbox directory
cd sandbox/tests

# run the tests
coverage run -m pytest --json-report --json-report-file=${cwd}/baselines/target.json test_*.py 

# generate the coverage report
coverage json -o ${cwd}/baselines/coverage_target.json

# print report to console
coverage report
 
cd $cwd

## LEGACY
src_dir="../2.4.2/"
cp -r ${src_dir}/* sandbox/scripts

# change to sandbox directory
cd sandbox/tests

# run the tests
coverage run -m pytest --json-report --json-report-file=${cwd}/baselines/legacy.json test_*.py 

# generate the coverage report
coverage json -o ${cwd}/baselines/coverage_legacy.json

# print report to console
coverage report