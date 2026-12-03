"""An external orchestrator tells the orchestrator where the pools it runs listen."""

import json

import pytest

from prime_rl.orchestrator.envs import with_peer_addresses

ADDRESSES = {("train", "reverse-text"): None, ("train", "remote"): "tcp://pool:5000", ("eval", "reverse-text"): None}


def test_without_peer_addresses_the_sources_keep_their_own(monkeypatch):
    monkeypatch.delenv("PRL_ENV_ADDRESSES", raising=False)

    assert with_peer_addresses(ADDRESSES) == ADDRESSES


def test_peer_addresses_fill_only_the_sources_without_one(monkeypatch):
    monkeypatch.setenv(
        "PRL_ENV_ADDRESSES",
        json.dumps(
            {"envs/train/reverse-text": "tcp://run-env-0-headless:5000", "envs/train/remote": "tcp://elsewhere:5000"}
        ),
    )

    assert with_peer_addresses(ADDRESSES) == {
        ("train", "reverse-text"): "tcp://run-env-0-headless:5000",
        ("train", "remote"): "tcp://pool:5000",
        ("eval", "reverse-text"): None,
    }


def test_a_peer_address_for_no_source_is_refused(monkeypatch):
    monkeypatch.setenv("PRL_ENV_ADDRESSES", json.dumps({"envs/train/typo": "tcp://x:5000"}))

    with pytest.raises(ValueError, match="envs/train/typo"):
        with_peer_addresses(ADDRESSES)
