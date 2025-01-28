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

# List of models
models=('gpt-4o' 'llama3-70b' 'o1-mini' 'gemini-2.0-flash-exp' 'gpt-4o-mini')

# Make sandbox
rm -rf sandbox
mkdir sandbox

for i in $(seq 0 $num_trials)
do
  echo "Trial $i"
  for method in "${methods[@]}"
  do
    for model in "${models[@]}"
    do
      for file in "${files[@]}"
      do
          # Refresh the sandbox
          cp -r "$TEMPLATE_DIR"/* sandbox

          src_dir="../2.2.0/trial-$i/$method/$model/$file"
          echo "Assessing $file in $src_dir (trial $i)"
          cp ../2.2.0/trial-${i}/${method}/${model}/${file} sandbox

          # Change to sandbox directory
          cd sandbox/tests || exit 1

          coverage run -a -m pytest test_*.py 
          coverage run -a -m pytest dev_tests/test_*.py

          coverage report

          # Return to original directory
          cd "$cwd" || exit 1
      done
      coverage json -o ${cwd}/coverage2/coverage_${method}_${model}_trial-${i}.json
      rm sandbox/tests/.coverage
    done
  done
done