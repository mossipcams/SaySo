from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from satellite.sayso.test_events import _install_test_handlers, _sounds


def _satellite(*, muted: bool = False, active: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        state=SimpleNamespace(muted=muted, timer_alarm=Mock()),
        _pipeline_active=active,
        _connection=SimpleNamespace(send_messages=Mock()),
        duck=Mock(),
        _emit=Mock(),
        _start_audio_streaming=Mock(),
    )


def test_wake_word_silences_a_ringing_timer(monkeypatch, tmp_path) -> None:
    protocol = _install_test_handlers(monkeypatch, _sounds(tmp_path))
    satellite = _satellite()

    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))

    satellite.state.timer_alarm.stop_ringing.assert_called_once_with(report_idle=False)
    satellite._start_audio_streaming.assert_called_once()


@pytest.mark.parametrize("ignored", [{"muted": True}, {"active": True}])
def test_ignored_wake_leaves_the_alarm_ringing(monkeypatch, tmp_path, ignored) -> None:
    protocol = _install_test_handlers(monkeypatch, _sounds(tmp_path))
    satellite = _satellite(**ignored)

    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))

    satellite.state.timer_alarm.stop_ringing.assert_not_called()
