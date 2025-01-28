#!/bin/bash

export SCIRIS_BACKEND='agg' # Don't open up figures

# save current directory
cwd=$(pwd)
echo "Current directory: $cwd"

# number of trials we nee do assess (minus-1)
num_trials=0

# List of methods
# methods=('aim-lc' 'aim-rc' 'aim-nc' 'aim-lcp')
methods=('aim-lcp')

# List of models
# models=('gpt-4o' 'gpt-4o-mini' 'gemini-2.0-flash-exp')
models=('gpt-4o-mini' 'gemini-2.0-flash-exp' 'o1-mini')
for method in "${methods[@]}"
do
  for model in "${models[@]}"
  do
    for i in $(seq 0 $num_trials)
    do
        rm -rf sandbox
        mkdir sandbox
        cp -r template/* sandbox

        src_dir="../2.2.0.choice/trial-$i/$method/$model"
        echo "Assessing $src_dir"
        cp -r ${src_dir}/* sandbox

        # use previous utils
        echo "Copying utils.py"
        cp template/typhoidsim/utils.py sandbox/typhoidsim

        # change to sandbox directory
        cd sandbox/tests

        # run the tests
        coverage run -m pytest test_*.py 
        coverage run -a -m pytest dev_tests/test_*.py

        # generate the coverage report
        coverage json -o ${cwd}/coverage_choice/coverage_${method}_${model}_trial-${i}.json

        # print report to console
        coverage report

        cd $cwd
    done
  done
done