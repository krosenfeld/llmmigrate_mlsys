import json
import sciris as sc


def write_txt(filename, data, append=False):
    """Write a list of strings to a text file"""
    sc.makefilepath(filename, makedirs=True)  # Ensure the directory exists
    # Open a file in write mode (this will overwrite if the file already exists).
    mode = "a" if append else "w"
    with open(filename, mode, encoding="utf-8") as f:
        if append:
            f.write("\n")
        f.write(data)


def write_jsonl(filename, data, append=False):
    """Write a list of dictionaries to a JSONL file"""
    sc.makefilepath(filename, makedirs=True)  # Ensure the directory exists
    # Open a file in write mode (this will overwrite if the file already exists).
    mode = "a" if append else "w"
    with open(filename, mode, encoding="utf-8") as f:
        for item in data:
            # Convert the dictionary to a JSON string
            line = json.dumps(item)
            # Write the JSON string followed by a newline
            f.write(line + "\n")


def read_jsonl(filename):
    """Read a list of dictionaries from a JSONL file"""
    # Loading data from saved file
    results = []
    with open(filename, "r") as file:
        for line in file:
            # Parsing the JSON string into a dict and appending to the list of results
            json_object = json.loads(line.strip())
            results.append(json_object)
    return results


def read_json(filename):
    """Read a dictionary from a JSON file"""
    with open(filename, "r") as file:
        return json.load(file)


def write_json(filename, data):
    """Write a dictionary to a JSON file"""
    sc.makefilepath(filename, makedirs=True)  # Ensure the directory exists
    with open(filename, "w") as file:
        json.dump(data, file, indent=2)
