from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from arrietty.training.review_store import AssignmentMismatch, ReviewConflict, ReviewStore, UnsupportedReviewSchema


def test_ratings_and_full_workflow_best_are_append_versioned(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path)
    assert store.rate("r1", "a1", "Mix:rock", 4, 0)["version"] == 1
    with pytest.raises(ReviewConflict) as conflict:
        ReviewStore(tmp_path).rate("r1", "a1", "Mix:rock", 5, 0)
    assert conflict.value.current_version == 1
    assert store.rate("r1", "a1", "Mix:rock", None, 1)["value"] is None
    store.mark_best("Mix:rock", "r1", "a1", True, 0)
    store.mark_best("Mix:jazz", "r2", "a2", True, 0)
    store.mark_best("Mix:rock", "r1", "a1", False, 1)
    reopened = ReviewStore(tmp_path).query([("r1", "a1", "Mix:rock"), ("r2", "a2", "Mix:jazz")])
    assert reopened["ratings"][0]["version"] == 2
    assert reopened["ratings"][0]["value"] is None
    assert [(item["workflow"], item["run_id"], item["version"]) for item in reopened["bests"]] == [
        ("Mix:rock", None, 2), ("Mix:jazz", "r2", 1),
    ]
    with pytest.raises(ReviewConflict):
        store.rate("r1", "a1", "Mix:rock", 3, 0, "legacy")
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT COUNT(*) FROM rating_events").fetchone()[0] == 2
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("DELETE FROM rating_events")
        db.rollback()
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("UPDATE best_events SET version = 99")


def test_transaction_race_has_one_winner(tmp_path: Path) -> None:
    stores = [ReviewStore(tmp_path), ReviewStore(tmp_path)]
    barrier = threading.Barrier(2)
    def write(index: int):
        barrier.wait()
        try:
            return stores[index].rate("r", "a", "A:B", index + 1, 0)
        except ReviewConflict as exc:
            return exc
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(write, range(2)))
    assert sum(isinstance(item, ReviewConflict) for item in results) == 1
    assert sum(isinstance(item, dict) for item in results) == 1
    assert ReviewStore(tmp_path).query([("r", "a", "A:B")])["ratings"][0]["version"] == 1


def test_blind_creation_race_lineage_and_reopen(tmp_path: Path) -> None:
    stores = [ReviewStore(tmp_path), ReviewStore(tmp_path)]
    identifier = "b-" + "a" * 32
    candidates = [("r1", "a1"), ("r2", "a2")]
    barrier = threading.Barrier(2)
    def create(index: int):
        barrier.wait()
        return stores[index].create_assignment(identifier, candidates if index == 0 else list(reversed(candidates)))
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(create, range(2)))
    assert first == second == ReviewStore(tmp_path).get_assignment(identifier)
    with pytest.raises(AssignmentMismatch):
        stores[0].create_assignment(identifier, [("r1", "a1"), ("r3", "a3")])
    label = first["items"][0]["label"]
    choice = stores[0].decide(identifier, label, 1)
    assert (choice["version"], choice["choice_label"], choice["choice_version"]) == (2, label, 2)
    with pytest.raises(ReviewConflict):
        stores[1].reveal(identifier, 1)
    revealed = ReviewStore(tmp_path).reveal(identifier, 2)
    assert revealed["revealed"] and revealed["choice_version"] == 2
    assert ReviewStore(tmp_path).alias_ref(identifier, label) == (first["items"][0]["run_id"], first["items"][0]["artifact_id"])
    history = ReviewStore(tmp_path).blind_history(identifier)["events"]
    assert [(item["event_type"], item["version"], item["mapping_version"]) for item in history] == [
        ("created", 1, 1), ("decision", 2, 1), ("reveal", 3, 1),
    ]


def test_future_and_unknown_unversioned_schemas_are_not_overwritten(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path)
    store.rate("r", "a", "workflow", 5, 0)
    with sqlite3.connect(store.path) as db:
        db.execute("PRAGMA user_version = 2")
    with pytest.raises(UnsupportedReviewSchema):
        ReviewStore(tmp_path)
    with pytest.raises(UnsupportedReviewSchema):
        store.query([("r", "a", "workflow")])
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT value FROM rating_events").fetchone()[0] == 5
        assert db.execute("PRAGMA user_version").fetchone()[0] == 2
    other = tmp_path / "other"
    state = other / ".arrietty"
    state.mkdir(parents=True)
    with sqlite3.connect(state / "reviews.sqlite3") as db:
        db.execute("CREATE TABLE unknown_data (value TEXT)")
        db.execute("INSERT INTO unknown_data VALUES ('keep')")
    with pytest.raises(UnsupportedReviewSchema):
        ReviewStore(other)
    with sqlite3.connect(state / "reviews.sqlite3") as db:
        assert db.execute("SELECT value FROM unknown_data").fetchone()[0] == "keep"
