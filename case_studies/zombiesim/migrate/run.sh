#!/bin/bash

# List of script names
# methods=("nc" "sc" "lc" "rc")
methods=("sc" "lc")
# Loop through each script name
for method in "${methods[@]}"
do
  if ! python migrate_${method}.py; then
    echo "Error: python failed for $method. Skipping..." >&2
  fi
done

# List of script names
# methods=("sc" "lc")
methods=("sc")
# Loop through each script name
for method in "${methods[@]}"
do
  if ! python migrate_${method}.py --patience 1; then
    echo "Error: python failed for $method. Skipping..." >&2
  fi
done