# puzzle generation (backtracking fill, unique-solution cell removal) adapted
# from https://github.com/alicommit-malp/sudoku

import os
import random
from multiprocessing import Pool

import datasets
import torch
from tqdm import tqdm

DIFFICULTY_TO_CLUES = {'easy': 40, 'medium': 35, 'hard': 30}


class SudokuTokenizer:
    # 0 empty, 1-9 digits, 10 row separator, 11 bos.
    # a sequence is [bos] puzzle(89) [bos] solution(89), 180 tokens
    def __init__(self):
        self.vocab_size = 12
        self.pad_token_id = None
        self.bos_token_id = 11
        self.row_separator_id = 10
        self.seq_len = 81 + 8
        self.prompt_len = 1 + self.seq_len + 1

    def __len__(self):
        return self.vocab_size

    def decode(self, ids):
        return ' '.join('_123456789|B'[int(t)] for t in ids)


def _is_valid(board, row, col, num):
    for i in range(9):
        if board[row][i] == num or board[i][col] == num:
            return False
    box_r, box_c = row - row % 3, col - col % 3
    for i in range(3):
        for j in range(3):
            if board[box_r + i][box_c + j] == num:
                return False
    return True


def _fill_grid(grid, rng):
    for i in range(9):
        for j in range(9):
            if grid[i][j] == 0:
                nums = list(range(1, 10))
                rng.shuffle(nums)
                for num in nums:
                    if _is_valid(grid, i, j, num):
                        grid[i][j] = num
                        if _fill_grid(grid, rng):
                            return True
                        grid[i][j] = 0
                return False
    return True


def _count_solutions(grid, limit=2):
    count = [0]

    def solve(g):
        if count[0] >= limit:
            return
        for i in range(9):
            for j in range(9):
                if g[i][j] == 0:
                    for num in range(1, 10):
                        if _is_valid(g, i, j, num):
                            g[i][j] = num
                            solve(g)
                            g[i][j] = 0
                            if count[0] >= limit:
                                return
                    return
        count[0] += 1

    solve([row[:] for row in grid])
    return count[0]


def _remove_cells(grid, num_clues, rng):
    to_remove, removed = 81 - num_clues, 0
    cells = [(r, c) for r in range(9) for c in range(9)]
    rng.shuffle(cells)
    for row, col in cells:
        if removed >= to_remove:
            break
        if grid[row][col] == 0:
            continue
        backup = grid[row][col]
        grid[row][col] = 0
        if _count_solutions(grid, limit=2) == 1:
            removed += 1
        else:
            grid[row][col] = backup
    return grid


def _generate_one(args):
    seed, num_clues = args
    rng = random.Random(seed)
    grid = [[0] * 9 for _ in range(9)]
    _fill_grid(grid, rng)
    solution = [row[:] for row in grid]
    return _remove_cells(grid, num_clues, rng), solution


def _generate_grids(num_needed, num_clues, seed, num_workers):
    # each puzzle has its own seed, so the result does not depend on num_workers
    puzzles, solutions, seen = [], [], set()
    task_seed = seed
    pbar = tqdm(total=num_needed, desc='Generating sudokus')
    while len(puzzles) < num_needed:
        remaining = num_needed - len(puzzles)
        n = remaining + remaining // 10 + 16
        tasks = [(task_seed + i, num_clues) for i in range(n)]
        task_seed += n
        pool = Pool(processes=num_workers) if num_workers > 1 else None
        results = pool.imap(_generate_one, tasks) if pool else map(_generate_one, tasks)
        for puzzle, solution in results:
            key = tuple(c for row in solution for c in row)
            if key in seen:
                continue
            seen.add(key)
            puzzles.append(puzzle)
            solutions.append(solution)
            pbar.update(1)
            if len(puzzles) >= num_needed:
                break
        if pool:
            pool.terminate()
            pool.join()
    pbar.close()
    return puzzles, solutions


def _tokenize(puzzles, solutions, tokenizer):
    bos, sep = tokenizer.bos_token_id, tokenizer.row_separator_id
    ids_all = []
    for puzzle, solution in zip(puzzles, solutions):
        ids = [bos]
        for grid in (puzzle, solution):
            for i in range(9):
                ids.extend(grid[i])
                if i < 8:
                    ids.append(sep)
            ids.append(bos)
        ids_all.append(ids[:-1])
    n = len(ids_all)
    return datasets.Dataset.from_dict({
        'input_ids': ids_all,
        'attention_mask': [[0] * tokenizer.prompt_len + [1] * tokenizer.seq_len] * n,
        'prompt_len': [tokenizer.prompt_len] * n})


def get_dataset(config, tokenizer):
    d = config.data
    path = os.path.join(d.cache_dir, f'sudoku_{d.difficulty}_train{d.num_train}'
                                     f'_valid{d.num_valid}_seed{d.data_seed}')
    if not os.path.exists(os.path.join(path, 'validation')):
        total = d.num_train + d.num_valid
        puzzles, solutions = _generate_grids(
            total, DIFFICULTY_TO_CLUES[d.difficulty], d.data_seed, d.num_workers)
        order = list(range(total))
        random.Random(d.data_seed).shuffle(order)
        puzzles = [puzzles[i] for i in order]
        solutions = [solutions[i] for i in order]
        datasets.DatasetDict({
            'train': _tokenize(puzzles[:d.num_train], solutions[:d.num_train],
                               tokenizer),
            'validation': _tokenize(puzzles[d.num_train:],
                                    solutions[d.num_train:], tokenizer),
        }).save_to_disk(path)
    return datasets.load_from_disk(path).with_format('torch')


def get_dataloaders(config, tokenizer, skip_train=False):
    ds, loader = get_dataset(config, tokenizer), config.loader
    train = None
    if not skip_train:
        train = torch.utils.data.DataLoader(
            ds['train'], batch_size=loader.batch_size,
            num_workers=loader.num_workers, pin_memory=loader.pin_memory,
            shuffle=True, persistent_workers=loader.num_workers > 0)
    valid = torch.utils.data.DataLoader(
        ds['validation'], batch_size=loader.eval_batch_size,
        num_workers=loader.num_workers, pin_memory=loader.pin_memory)
    return train, valid
