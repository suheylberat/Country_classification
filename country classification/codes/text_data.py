import io
import os
import unicodedata
import string
import glob
import random

ALL_LETTERS = string.ascii_letters + string.digits + " .,;:'\"!?-()[]/%$&"
N_LETTERS = len(ALL_LETTERS)


def unicode_to_ascii(s):
    return ''.join(
        c for c in unicodedata.normalize('NFD', s)
        if unicodedata.category(c) != 'Mn' and c in ALL_LETTERS
    )


def load_data(pattern='data/authenticity/*.txt'):
    category_lines = {}
    all_categories = []

    # Resolve pattern relative to repository layout regardless of CWD
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    resolved_pattern = os.path.join(base_dir, *pattern.split('/'))

    def find_files(path):
        return glob.glob(path)

    def read_lines(filename):
        lines = io.open(filename, encoding='utf-8').read().strip().split('\n')
        lines = [line for line in lines if line.strip() != '']
        return [unicode_to_ascii(line) for line in lines]

    for filename in find_files(resolved_pattern):
        category = os.path.splitext(os.path.basename(filename))[0]
        all_categories.append(category)
        lines = read_lines(filename)
        category_lines[category] = lines

    if len(all_categories) == 0:
        raise RuntimeError(
            f"No data files found for pattern: {resolved_pattern}. "
            "Create Real.txt and Fake.txt under country classification/data/authenticity/."
        )

    return category_lines, all_categories


def letter_to_index(letter):
    return ALL_LETTERS.find(letter)


def letter_to_tensor(letter):
    import torch  # lazy import to avoid hard dependency for sklearn pipeline
    tensor = torch.zeros(1, N_LETTERS)
    idx = letter_to_index(letter)
    if idx != -1:
        tensor[0][idx] = 1
    return tensor


def line_to_tensor(line):
    import torch  # lazy import to avoid hard dependency for sklearn pipeline
    tensor = torch.zeros(len(line), 1, N_LETTERS)
    for i, letter in enumerate(line):
        idx = letter_to_index(letter)
        if idx != -1:
            tensor[i][0][idx] = 1
    return tensor


def random_training_example(category_lines, all_categories):
    def random_choice(a):
        random_idx = random.randint(0, len(a) - 1)
        return a[random_idx]

    category = random_choice(all_categories)
    line = random_choice(category_lines[category])
    # category_tensor and line_tensor are only needed by torch training path
    try:
        import torch  # optional
        category_tensor = torch.tensor([all_categories.index(category)], dtype=torch.long)
        line_tensor = line_to_tensor(line)
    except Exception:
        category_tensor, line_tensor = None, None
    return category, line, category_tensor, line_tensor