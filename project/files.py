"""
Tools for looking at the diffs
"""

from pathlib import Path
import sciris as sc
import re

__all__ = ['Diff']

def parse_diff(diff_output):
    """
    Parses the output of a `diff` command and returns a list of dictionaries
    containing the diff information.

    Args:
        diff_output (str): The output of the `diff` command as a string.

    Returns:
        list of dict: A list of dictionaries with keys:
            - "lines": [line_start, line_finish]
            - "from": string (with the < lines concatenated)
            - "to": string (with the > lines concatenated)
    """
    diffs = []
    lines = diff_output.splitlines()

    i = 0
    while i < len(lines):
        match = re.match(r'(?P<start>\d+)(,(?P<end>\d+))?[acd](?P<other_start>\d+)', lines[i])
        if match:
            id = lines[i]
            line_start = int(match.group('start'))
            line_finish = int(match.group('end') or line_start)
            other_line_start = int(match.group('other_start'))

            # Collect "from" (<) and "to" (>) lines
            from_lines = []
            to_lines = []

            i += 1
            while i < len(lines) and (lines[i].startswith('<') or lines[i].startswith('>') or lines[i].startswith('---')):
                if lines[i].startswith('<'):
                    from_lines.append(lines[i][2:])
                elif lines[i].startswith('>'):
                    to_lines.append(lines[i][2:])
                i += 1

            diffs.append(sc.objdict({
                "id": id,
                "lines": [line_start, line_finish],
                "other_line_start": other_line_start, # TODO: add other_line_end
                "from": "\n".join(from_lines),
                "to": "\n".join(to_lines),
            }))
        else:
            i += 1

    return diffs

def basic_parse_diff(diff_output):
    """
    Parses the output of a `diff` command and returns a list of dictionaries
    containing the diff information.

    Args:
        diff_output (str): The output of the `diff` command as a string.

    Returns:
        list of dict: A list of dictionaries with keys:
            - "lines": [line_start, line_finish]
            - "diff": string with the diff
    """
    diffs = []
    lines = diff_output.splitlines()

    i = 0
    while i < len(lines):
        match = re.match(r'(?P<start>\d+)(,(?P<end>\d+))?[acd](?P<other_start>\d+)', lines[i])
        if match:
            id = lines[i]
            line_start = int(match.group('start'))
            line_finish = int(match.group('end') or line_start)

            this_diff = id + '\n'

            i += 1
            while i < len(lines) and (lines[i].startswith('<') or lines[i].startswith('>') or lines[i].startswith('---')):
                this_diff += lines[i] + '\n'
                i += 1

            diffs.append({
                "id": id,
                "lines": [line_start, line_finish],
                "diff": this_diff
            })
        else:
            i += 1

    return diffs

class Diff(sc.prettyobj):
    def __init__(self, file1, file2, label=None, parser=parse_diff):
        self.file1 = sc.makepath(file1)
        self.file2 = sc.makepath(file2)
        self.label = label

        self.check_files()
        self.diff_str = self.create_diff()
        self.diffs = parser(self.diff_str)
        return

    def check_files(self):
        assert self.file1.exists(), f"File {self.file1} does not exist"
        assert self.file2.exists(), f"File {self.file2} does not exist"

    def create_diff(self):
        """ Create the diff """
        return sc.runcommand(f'diff {self.file1} {self.file2}')

    def get_diffs_by_lines(self, lines:list):
        """ Get the diffs overlapping a line range """
        assert len(lines) == 2, f"Expected a list of two lines, got {lines}"
        line_list = list(range(lines[0], lines[1]+1))
        diffs = ''
        for diff in self.diff_list:
            if ((diff['lines'][0] in line_list) or (diff['lines'][1] in line_list)) or \
                diff['lines'][0] < line_list[0] and diff['lines'][1] > line_list[-1]:
                diffs += diff['diff']
        return diffs


if __name__ == '__main__':
    dir = Path('/home/krosenfeld/projects/llmmigrate_paper/case_studies/zombiesim')
    file1 = dir / '0.5.3' / 'zombie.py'
    file2 = dir / '2.1.1' / 'mig_human' / 'zombie.py'
    diff = Diff(file1, file2)
    print("pause")