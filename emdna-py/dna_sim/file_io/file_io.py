from pathlib import Path

def read_file(filename, directory="."):
    return (Path(directory) / filename).read_text().splitlines()

def write_file(filename, content, directory="."):
    (Path(directory) / filename).write_text(content)

def read_key_value_file(filename, sep='=', comment='#'):
    return dict(line.split(sep, 1) for line in read_file(filename) 
                if sep in line and not line.startswith(comment))