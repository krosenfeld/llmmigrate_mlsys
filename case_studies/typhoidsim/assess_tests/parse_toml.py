import toml
import sys

def extract_files(toml_file):
    with open(toml_file, 'r') as f:
        config = toml.load(f)['config']
    files = config.get("files", [])  # Assuming "files" is the key with the list of files
    for file in files:
        print(file)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python parse_toml.py <path-to-toml-file>", file=sys.stderr)
        sys.exit(1)

    toml_file = sys.argv[1]
    extract_files(toml_file)