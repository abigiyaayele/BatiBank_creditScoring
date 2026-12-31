import pytest

from batibank_scoring.data import DataError, load_transactions


def write(frame, tmp_path):
    path = tmp_path / "file.csv"
    frame.to_csv(path, index=False)
    return path


def test_loads_in_time_order_with_plain_ids(transactions, raw):
    assert len(transactions) == len(raw)
    assert transactions["TransactionStartTime"].is_monotonic_increasing
    assert transactions["CustomerId"].str.fullmatch(r"\d+").all()


def test_both_id_formats_give_the_same_data(raw, transactions, tmp_path):
    numbers = raw.copy()
    for column in ["TransactionId", "CustomerId", "ProviderId", "ProductId", "ChannelId"]:
        numbers[column] = numbers[column].str.extract(r"(\d+)", expand=False)
    loaded, _ = load_transactions(write(numbers, tmp_path))
    assert loaded.equals(transactions)


def test_missing_file_says_where_to_look(tmp_path):
    with pytest.raises(DataError, match="README"):
        load_transactions(tmp_path / "nothing.csv")


def test_missing_column_is_named(raw, tmp_path):
    with pytest.raises(DataError, match="Amount"):
        load_transactions(write(raw.drop(columns="Amount"), tmp_path))


def test_exact_duplicates_are_dropped_and_counted(raw, tmp_path):
    doubled = raw.loc[[*raw.index, 0, 1]]
    loaded, quality = load_transactions(write(doubled, tmp_path))
    assert quality.duplicate_rows == 2
    assert len(loaded) == len(raw)


def test_one_id_with_two_amounts_is_refused(raw, tmp_path):
    changed = raw.copy()
    changed.loc[1, "TransactionId"] = changed.loc[0, "TransactionId"]
    with pytest.raises(DataError, match="repeat with different details"):
        load_transactions(write(changed, tmp_path))


def test_a_few_bad_rows_are_removed_and_counted(raw, tmp_path):
    broken = raw.copy()
    broken.loc[0, "TransactionStartTime"] = "not a date"
    broken.loc[1, "CustomerId"] = None
    broken.loc[2, "FraudResult"] = 5
    loaded, quality = load_transactions(write(broken, tmp_path))
    assert quality.invalid_rows == 3
    assert len(loaded) == len(raw) - 3


def test_many_bad_rows_stop_the_run(raw, tmp_path):
    broken = raw.copy()
    broken.loc[: len(raw) // 10, "Amount"] = None
    with pytest.raises(DataError, match="invalid"):
        load_transactions(write(broken, tmp_path))


def test_made_up_data_is_not_taken_for_the_original(data_path):
    assert not load_transactions(data_path)[1].matches_original_file
