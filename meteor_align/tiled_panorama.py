"""Output tile grid shared by large-image jobs."""
from collections.abc import Sequence

TILE_SIZE = 1024


class _TileIds(Sequence):
    def __init__(self, size, indices=None):
        self.width, self.height = map(int, size)
        self.columns = (self.width + TILE_SIZE - 1) // TILE_SIZE
        rows = (self.height + TILE_SIZE - 1) // TILE_SIZE
        self.indices = range(self.columns * rows) if indices is None else indices

    def box(self, index):
        row, column = divmod(self.indices[index], self.columns)
        left, top = column * TILE_SIZE, row * TILE_SIZE
        return left, top, min(self.width, left + TILE_SIZE), min(self.height, top + TILE_SIZE)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return _TileIds((self.width, self.height), self.indices[index])
        return '-'.join(map(str, self.box(index)))

    def __eq__(self, other):
        if not isinstance(other, Sequence):
            return NotImplemented
        return len(self) == len(other) and all(left == right for left, right in zip(self, other))


def tile_ids(size):
    """Return a row-major view of tile IDs and their output rectangles."""
    return _TileIds(size)
