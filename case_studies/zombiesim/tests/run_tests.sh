#!/bin/bash
# MODULE='../2.1.1/trial-1/aim-lc/llama3-70b' pytest test_zombie.py

# List of model names
model_names=("gpt-4o-mini" "gpt-4o" "o1-mini" "o1" "gemini-2.0-flash-exp" "llama3-70b")

# List of trial name
trial_names=("trial-1")

# List of method names
method_names=("mig-human" "aim-nc" "aim-sc" "aim-lc")
report_dir="reports"
# dir_names=("mig-human" "aim-nc" "aim-scp" "aim-lcp")
# report_dir="reports-patience"

# Directory for reports
# Create the report directory if it does not exist
if [ ! -d "$report_dir" ]; then
  mkdir -p "$report_dir"
fi

# Loop through each directory name
for method_name in "${method_names[@]}"
do
  # Check if the directory name begins with "aim"
  if [[ $method_name == aim* ]]; then
    # Loop through each trail name
    for trial_name in "${trial_names[@]}"
    do
      # Loop through each model name
      for model_name in "${model_names[@]}"
      do
        MODULE="../2.1.1/$trial_name/$method_name/$model_name"
        export MODULE
        coverage_file="${report_dir}/${method_name}:${model_name}:${trial_name}:coverage.json"
    
        echo "Running pytest for $MODULE with model $model_name..."
        if ! pytest test_zombie.py --json-report --json-report-file="$coverage_file"; then
          echo "Error: pytest failed for $MODULE with model $model_name. Skipping..." >&2
        fi
      done
    done
  else
    MODULE="../2.1.1/$method_name"
    export MODULE
    coverage_file="${report_dir}/${method_name}:coverage.json"

    echo "Running pytest for $MODULE..."
      if ! pytest test_zombie.py --json-report --json-report-file="$coverage_file"; then
      echo "Error: pytest failed for $MODULE. Skipping..." >&2
    fi
  fi
done