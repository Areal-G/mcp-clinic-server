from datetime import UTC, date, datetime, time, timedelta

import pytest

from clinic_mcp.config import CLINIC_TZ
from clinic_mcp.errors import ClinicError
from clinic_mcp.scheduling import closes_early, describe, grid_starts, on_grid, open_blocks, to_local

MORNING = [(time(8), time(12))]


def test_grid_fits_whole_visits_inside_the_block() -> None:
    starts = grid_starts(date(2026, 6, 9), MORNING, 30)
    local = [s.strftime("%H:%M") for s in starts]
    assert local[0] == "08:00"
    assert local[-1] == "11:30"  # 11:30 + 30 min ends exactly at noon
    assert len(local) == 15
    assert all(s.tzinfo is CLINIC_TZ for s in starts)


def test_a_visit_longer_than_the_block_has_no_slot() -> None:
    assert grid_starts(date(2026, 6, 9), [(time(8), time(8, 45))], 60) == []


def test_two_blocks_leave_the_lunch_hour_out() -> None:
    starts = grid_starts(date(2026, 6, 9), [(time(8), time(12)), (time(13), time(17))], 60)
    hours = {s.hour for s in starts}
    assert 12 not in hours
    assert min(starts).hour == 8
    assert max(starts).strftime("%H:%M") == "16:00"


def test_daylight_saving_start_keeps_local_times_and_shifts_utc() -> None:
    # 8 March 2026: clocks go from 2:00 to 3:00 AM. Monday after: EDT (UTC-4); the Friday before: EST (UTC-5).
    before = grid_starts(date(2026, 3, 6), MORNING, 15)[0]
    after = grid_starts(date(2026, 3, 9), MORNING, 15)[0]
    assert before.strftime("%H:%M") == after.strftime("%H:%M") == "08:00"
    assert before.astimezone(UTC).hour == 13
    assert after.astimezone(UTC).hour == 12


def test_hours_that_do_not_exist_on_the_switch_day_are_skipped() -> None:
    # A (made-up) night block across the skipped hour has no valid start before 3:00 AM.
    starts = grid_starts(date(2026, 3, 8), [(time(2), time(4))], 15)
    assert starts == []


def test_repeated_hour_on_daylight_saving_end_uses_the_first_occurrence() -> None:
    starts = grid_starts(date(2026, 11, 1), [(time(1), time(1, 30))], 15)
    assert [s.utcoffset() for s in starts] == [timedelta(hours=-4)] * 2


def test_on_grid_works_in_local_time_whatever_the_offset() -> None:
    assert on_grid(datetime(2026, 6, 9, 13, 15, tzinfo=UTC))  # 09:15 EDT
    assert not on_grid(datetime(2026, 6, 9, 13, 10, tzinfo=UTC))
    assert not on_grid(datetime(2026, 6, 9, 13, 15, 30, tzinfo=UTC))


def test_naive_times_are_refused() -> None:
    with pytest.raises(ClinicError) as caught:
        to_local(datetime(2026, 6, 9, 9, 15))
    assert caught.value.code == "invalid_input"


def test_describe_reads_like_a_person_would_say_it() -> None:
    assert describe(datetime(2026, 3, 10, 13, 15, tzinfo=UTC)) == "Tue 10 Mar 2026, 9:15 AM ET"
    assert describe(datetime(2026, 12, 1, 18, 0, tzinfo=UTC)) == "Tue 1 Dec 2026, 1:00 PM ET"


@pytest.mark.parametrize(
    ("day", "closes"),
    [
        (date(2026, 1, 1), time.min),  # New Year's Day
        (date(2026, 5, 25), time.min),  # Memorial Day: last Monday of May
        (date(2026, 7, 4), time.min),
        (date(2026, 9, 7), time.min),  # Labor Day: first Monday of September
        (date(2026, 11, 26), time.min),  # Thanksgiving: fourth Thursday of November
        (date(2026, 12, 25), time.min),
        (date(2026, 11, 25), time(13)),  # the day before Thanksgiving
        (date(2026, 12, 24), time(13)),
        (date(2027, 11, 25), time.min),  # Thanksgiving 2027
        (date(2026, 12, 23), None),
        (date(2026, 5, 18), None),
    ],
)
def test_holiday_closures(day: date, closes: time | None) -> None:
    assert closes_early(day) == closes


def test_an_early_closure_cuts_the_afternoon() -> None:
    day = [(time(8), time(12)), (time(13), time(17))]
    assert open_blocks(date(2026, 12, 24), day) == [(time(8), time(12))]
    assert open_blocks(date(2026, 12, 25), day) == []
    assert open_blocks(date(2026, 12, 23), day) == day
