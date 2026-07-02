import pandas as pd
from typing import List, Tuple

def purged_walk_forward_split(dates: List[pd.Timestamp],
                               train_window=252,
                               test_window=63,
                               embargo=5) -> List[Tuple]:
    dates = sorted(dates)
    splits = []
    for i in range(train_window, len(dates) - test_window - embargo + 1, test_window):
        train_start = max(0, i - train_window)
        train_end = i
        test_start = i + embargo
        test_end = test_start + test_window
        if test_end > len(dates):
            break
        train = dates[train_start:train_end]
        test = dates[test_start:test_end]
        splits.append((train, test))
    return splits