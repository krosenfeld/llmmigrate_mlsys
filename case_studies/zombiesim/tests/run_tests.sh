#!/bin/bash

# List of directory names
dir_names=("mig_human" "aim_nc" "aim_sc" "aim_lc")
# List of model names
model_names=("gpt-4o-mini" "gpt-4o" "o1-mini")

# Loop through each directory name
for dir_name in "${dir_names[@]}"
do
  # Check if the directory name begins with "aim"
  if [[ $dir_name == aim* ]]; then
    # Loop through each model name
    for model_name in "${model_names[@]}"
    do
      MODULE="../2.1.1/$dir_name/$model_name"
      export MODULE
      coverage_file="reports/${dir_name}:${model_name}:coverage.json"

      echo "Running pytest for $MODULE with model $model_name..."
      if ! pytest --cov='.' --cov-report=term-missing --cov-report=json:"$coverage_file"; then
        echo "Error: pytest failed for $MODULE with model $model_name. Skipping..." >&2
      fi
    done
  else
    MODULE="../2.1.1/$dir_name"
    export MODULE
    coverage_file="reports/${dir_name}:coverage.json"

    echo "Running pytest for $MODULE..."
    if ! pytest --cov='.' --cov-report=term-missing --cov-report=json:"$coverage_file"; then
      echo "Error: pytest failed for $MODULE. Skipping..." >&2
    fi
  fi
done