#!/bin/bash

export SCIRIS_BACKEND='agg' # Don't open up figures

# Save current directory
cwd=$(pwd)
echo "Current directory: $cwd"

# Define absolute path to template directory
TEMPLATE_DIR="$cwd/template"
if [ ! -d "$TEMPLATE_DIR" ]; then
    echo "Error: 'template/' directory does not exist at $TEMPLATE_DIR"
    exit 1
fi

# Number of trials we need to assess (minus-1)
num_trials=2

# List of methods
methods=('aim-lc' 'aim-rc' 'aim-nc' 'aim-lcp')

# List of files
TOML_FILE="../migrate/migrate.toml"
readarray -t files < <(python3 parse_toml.py "$TOML_FILE")
for file in "${files[@]}"
do
  echo "Running analysis for $file"
done
files=('typhoidsim/typhoid.py')

# List of models
models=('gpt-4o' 'llama3-70b' 'o1-mini' 'gemini-2.0-flash-exp' 'gpt-4o-mini')

# Make sandbox
rm -rf sandbox
mkdir sandbox
cp -r "$TEMPLATE_DIR"/* sandbox

# Change to sandbox directory
cd sandbox/tests || exit 1

for i in $(seq 0 $num_trials)
do
  echo "Trial $i"
  for method in "${methods[@]}"
  do
    for model in "${models[@]}"
    do
      for file in "${files[@]}"
      do
          # Refresh the sandbox (TEMPLATE_DIR is an absolute path)
          cp -r "$TEMPLATE_DIR"/* ..

          # copy our file over
          src_dir="$cwd/../2.2.0/trial-$i/$method/$model"
          echo "Assessing $file in $src_dir (trial $i)"
          cp ${src_dir}/${file} ../${file}

          # Figure out the file stem
          arrfile=(${file//// })
          filename=${arrfile[-1]}
          arrstem=(${filename//./ })
          stem=${arrstem[0]}

          # Run the tests
          coverage run -m pytest test_*.py 
          # coverage run -a -m pytest dev_tests/test_*.py

          # print report
          coverage report

          # generate the coverage report
          coverage json -o ${cwd}/coverage3/coverage_tests_${method}_${model}_trial-${i}_${stem}.json          
      done

    done
  done
done