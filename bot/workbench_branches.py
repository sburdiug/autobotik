"""Identify and match branches across workbench snapshots."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import datetime, timezone


def branch_scope(snapshot: dict) -> tuple[str, str, str]:
    return (
        str(snapshot.get("owner_profile_id") or snapshot.get("profile_id") or ""),
        (snapshot.get("channel") or "").casefold(),
        (snapshot.get("bot_login") or "").casefold(),
    )


def branch_components(snapshot: dict, reviews: Iterable[dict] = ()) -> dict[str, list[str]]:
    """Return in-window threads, with any supplied edits applied to the graph."""
    visible = {row["id"] for row in snapshot.get("event_rows", ()) if row.get("in_window")}
    parents = {}
    for edge in (snapshot.get("analysis") or {}).get("thread_edges", ()):
        child, parent = edge["child_event_id"], edge["parent_event_id"]
        if child in visible and parent in visible:
            parents[child] = parent if parents.get(child, parent) == parent else None
    for review in reviews:
        child, parent = review.get("edge_child"), review.get("edge_parent")
        if child in visible:
            if parent in visible:
                parents[child] = parent
            elif not parent:
                parents.pop(child, None)

    components = {}
    roots = {}
    for child in parents:
        path = set()
        root = child
        while root in parents and root not in roots and root not in path:
            path.add(root)
            root = parents[root]
        root = None if root in path else roots.get(root, root)
        for event_id in path:
            roots[event_id] = root
        if root is not None:
            components.setdefault(root, [root]).append(child)
    return components


def _snapshot_member_keys(snapshot: dict) -> dict[str, str]:
    keys = {}
    for row in snapshot.get("event_rows", ()):
        if not row.get("in_window"):
            continue
        event_id = row["id"]
        if event_id.startswith("twitch:") and row["source"] == "chat":
            keys[event_id] = event_id
            continue
        try:
            stamp = datetime.fromisoformat(row.get("occurred_at") or "")
            stamp = stamp.replace(tzinfo=stamp.tzinfo or timezone.utc).astimezone(timezone.utc)
        except (ValueError, OverflowError):
            continue
        keys[event_id] = f"local:{row['source']}:{event_id}@{stamp.isoformat()}"
    return keys


def branch_member_keys(snapshot: dict, event_ids: Iterable[str]) -> set[str]:
    """Use native Twitch IDs or bind local IDs to the event's occurrence time."""
    keys = _snapshot_member_keys(snapshot)
    return {keys[event_id] for event_id in event_ids if event_id in keys}


def _branches_by_member(snapshot: dict, saved: dict[str, dict]) -> dict[str, set[str]]:
    scope = branch_scope(snapshot)
    branches = defaultdict(set)
    for branch_id, row in saved.items():
        if branch_scope(row["snapshot"]) == scope:
            for key in row["member_keys"]:
                branches[key].add(branch_id)
    return branches


def _matching_branches(member_keys: Iterable[str], branches: dict[str, set[str]]) -> set[str]:
    return {branch_id for key in member_keys for branch_id in branches.get(key, ())}


def branch_candidates(snapshot: dict, event_ids: Iterable[str], saved: dict[str, dict]) -> list[str]:
    return sorted(_matching_branches(branch_member_keys(snapshot, event_ids), _branches_by_member(snapshot, saved)))


def match_branches(snapshot: dict, components: dict[str, list[str]], saved: dict[str, dict]) -> dict[str, str]:
    """Match a component only when both sides have exactly one overlapping branch."""
    if not components or not saved:
        return {}
    branches = _branches_by_member(snapshot, saved)
    keys = _snapshot_member_keys(snapshot)
    overlaps = {
        root: _matching_branches((keys[event_id] for event_id in members if event_id in keys), branches)
        for root, members in components.items()
    }
    counts = Counter(branch_id for candidates in overlaps.values() for branch_id in candidates)
    matches = {}
    for root, candidates in overlaps.items():
        if len(candidates) == 1:
            branch_id, = candidates
            if counts[branch_id] == 1:
                matches[root] = branch_id
    return matches
