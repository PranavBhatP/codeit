from collections import OrderedDict


class BoundedCache:
    """Small LRU cache mapping str keys to int values."""

    def __init__(self, capacity):
        self.capacity = capacity
        self._data: OrderedDict[str, int] = OrderedDict()

    def get(self, key):
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key, value):
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = value
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def __len__(self):
        return len(self._data)
