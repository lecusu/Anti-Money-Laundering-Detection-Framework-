"""
Guardian-Sleuth: topology mining helpers.

Builds overlapping-window hyperedges that better match fiat AML behavior than
maximal cliques do. The mined structures prioritize:
  - shared-destination funnels
  - shared-origin dispersal
  - intermediary chain roles
  - k-core communities
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd

DEFAULT_WINDOW_HOURS = 24
DEFAULT_WINDOW_STEP_HOURS = 12
DEFAULT_MAX_HYPEREDGE_SIZE = 20


def is_internal_account(account_id: str | None) -> bool:
    return str(account_id or "").startswith("C")


def encode_hyperedge_id(
    kind: str,
    anchor: str,
    window_start: pd.Timestamp,
    sequence: int,
) -> str:
    ts = pd.Timestamp(window_start).strftime("%Y%m%d%H%M")
    return f"{kind}|{anchor}|{ts}|{sequence:04d}"


def parse_hyperedge_id(hyperedge_id: str) -> dict[str, str]:
    parts = str(hyperedge_id).split("|")
    if len(parts) >= 4:
        return {
            "kind": parts[0],
            "anchor": parts[1],
            "window_start_key": parts[2],
            "sequence": parts[3],
        }
    return {
        "kind": "unknown",
        "anchor": "",
        "window_start_key": "",
        "sequence": "",
    }


def _window_iter(
    tx_df: pd.DataFrame,
    window_hours: int,
    step_hours: int,
):
    df = tx_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    if df.empty:
        return

    start = df["timestamp"].min().floor("h")
    end = df["timestamp"].max().ceil("h")
    window_delta = pd.Timedelta(hours=window_hours)
    step_delta = pd.Timedelta(hours=step_hours)

    cursor = start
    while cursor <= end:
        window_end = cursor + window_delta
        window_df = df[(df["timestamp"] >= cursor) & (df["timestamp"] < window_end)]
        yield cursor, window_end, window_df
        cursor += step_delta


def _ranked_nodes(series: pd.Series, limit: int) -> list[str]:
    ranked = (
        series.groupby(series.index)
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )
    return ranked[:limit]


def _append_hyperedge(
    out: list[dict[str, Any]],
    *,
    kind: str,
    anchor: str,
    members: list[str],
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    sequence: int,
) -> int:
    unique_members = list(dict.fromkeys(str(m) for m in members if pd.notna(m)))
    if len(unique_members) < 3:
        return sequence

    out.append({
        "hyperedge_id": encode_hyperedge_id(kind, anchor, window_start, sequence),
        "kind": kind,
        "anchor": anchor,
        "members": unique_members,
        "size": len(unique_members),
        "window_start": window_start,
        "window_end": window_end,
    })
    return sequence + 1


def _shared_destination_hyperedges(
    win_df: pd.DataFrame,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    max_size: int,
    sequence: int,
) -> tuple[list[dict[str, Any]], int]:
    edges: list[dict[str, Any]] = []
    grouped = win_df.groupby("account_to", dropna=True)
    for dest, grp in grouped:
        src_amounts = grp.groupby("account_from", dropna=True)["amount"].sum()
        sources = src_amounts.sort_values(ascending=False).index.tolist()
        sources = [src for src in sources if src != dest][: max_size - 1]
        if len(sources) >= 2:
            sequence = _append_hyperedge(
                edges,
                kind="shared_destination",
                anchor=str(dest),
                members=sources + [str(dest)],
                window_start=window_start,
                window_end=window_end,
                sequence=sequence,
            )
    return edges, sequence


def _shared_origin_hyperedges(
    win_df: pd.DataFrame,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    max_size: int,
    sequence: int,
) -> tuple[list[dict[str, Any]], int]:
    edges: list[dict[str, Any]] = []
    grouped = win_df.groupby("account_from", dropna=True)
    for src, grp in grouped:
        dst_amounts = grp.groupby("account_to", dropna=True)["amount"].sum()
        dests = dst_amounts.sort_values(ascending=False).index.tolist()
        dests = [dest for dest in dests if dest != src][: max_size - 1]
        if len(dests) >= 2:
            sequence = _append_hyperedge(
                edges,
                kind="shared_origin",
                anchor=str(src),
                members=[str(src)] + dests,
                window_start=window_start,
                window_end=window_end,
                sequence=sequence,
            )
    return edges, sequence


def _intermediary_chain_hyperedges(
    win_df: pd.DataFrame,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    max_size: int,
    sequence: int,
) -> tuple[list[dict[str, Any]], int]:
    edges: list[dict[str, Any]] = []
    inbound = win_df.groupby("account_to", dropna=True)
    outbound = win_df.groupby("account_from", dropna=True)
    candidate_nodes = set(inbound.groups) & set(outbound.groups)

    for anchor in candidate_nodes:
        in_grp = inbound.get_group(anchor)
        out_grp = outbound.get_group(anchor)

        upstream = (
            in_grp.groupby("account_from", dropna=True)["amount"]
            .sum()
            .sort_values(ascending=False)
            .index.tolist()
        )
        downstream = (
            out_grp.groupby("account_to", dropna=True)["amount"]
            .sum()
            .sort_values(ascending=False)
            .index.tolist()
        )

        upstream = [node for node in upstream if node != anchor]
        downstream = [node for node in downstream if node != anchor]
        if not upstream or not downstream:
            continue

        room = max(max_size - 1, 1)
        n_up = max(1, min(len(upstream), room // 2 or 1))
        n_down = max(1, min(len(downstream), room - n_up))
        members = upstream[:n_up] + [str(anchor)] + downstream[:n_down]

        if len(set(members)) >= 3:
            sequence = _append_hyperedge(
                edges,
                kind="intermediary_chain",
                anchor=str(anchor),
                members=members,
                window_start=window_start,
                window_end=window_end,
                sequence=sequence,
            )
    return edges, sequence


def _k_core_components(
    nodes: list[str],
    undirected_edges: list[tuple[str, str]],
    k: int,
) -> list[list[str]]:
    adjacency: dict[str, set[str]] = {node: set() for node in nodes}
    for left, right in undirected_edges:
        if left == right:
            continue
        adjacency.setdefault(left, set()).add(right)
        adjacency.setdefault(right, set()).add(left)

    active = set(adjacency)
    changed = True
    while changed:
        changed = False
        low_degree = [
            node for node in list(active)
            if len(adjacency.get(node, set()) & active) < k
        ]
        if low_degree:
            active -= set(low_degree)
            changed = True

    seen: set[str] = set()
    components: list[list[str]] = []
    for node in sorted(active):
        if node in seen:
            continue
        stack = [node]
        component: list[str] = []
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            component.append(current)
            stack.extend(sorted((adjacency.get(current, set()) & active) - seen))
        if len(component) >= max(3, k + 1):
            components.append(sorted(component))
    return components


def _k_core_hyperedges(
    win_df: pd.DataFrame,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    max_size: int,
    sequence: int,
) -> tuple[list[dict[str, Any]], int]:
    nodes = sorted(set(win_df["account_from"].tolist()) | set(win_df["account_to"].tolist()))
    if len(nodes) < 3:
        return [], sequence

    edge_pairs = {
        tuple(sorted((str(frm), str(to))))
        for frm, to in zip(win_df["account_from"].tolist(), win_df["account_to"].tolist())
        if pd.notna(frm) and pd.notna(to) and frm != to
    }
    edges = list(edge_pairs)

    out: list[dict[str, Any]] = []
    for k in (3, 2):
        for component in _k_core_components(nodes, edges, k):
            if len(component) > max_size:
                component = component[:max_size]
            sequence = _append_hyperedge(
                out,
                kind=f"k_core_{k}",
                anchor=component[0],
                members=component,
                window_start=window_start,
                window_end=window_end,
                sequence=sequence,
            )
    return out, sequence


def dedupe_hyperedges(hyperedges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: dict[tuple[str, str, tuple[str, ...]], dict[str, Any]] = {}
    for edge in hyperedges:
        members = tuple(sorted(str(member) for member in edge["members"]))
        key = (str(edge["kind"]), str(edge["anchor"]), members)
        current = deduped.get(key)
        if current is None or pd.Timestamp(edge["window_start"]) < pd.Timestamp(current["window_start"]):
            deduped[key] = {
                **edge,
                "members": list(members),
                "size": len(members),
            }
    return sorted(
        deduped.values(),
        key=lambda edge: (-int(edge["size"]), str(edge["kind"]), str(edge["anchor"])),
    )


def build_hyperedges(
    tx_df: pd.DataFrame,
    *,
    window_hours: int = DEFAULT_WINDOW_HOURS,
    step_hours: int = DEFAULT_WINDOW_STEP_HOURS,
    max_hyperedge_size: int = DEFAULT_MAX_HYPEREDGE_SIZE,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """
    Mine overlapping-window AML hyperedges and index them by account.
    """
    if tx_df.empty:
        return {}, []

    hyperedges: list[dict[str, Any]] = []
    sequence = 0

    for window_start, window_end, win_df in _window_iter(tx_df, window_hours, step_hours):
        if win_df.empty:
            continue

        for builder in (
            _shared_destination_hyperedges,
            _shared_origin_hyperedges,
            _intermediary_chain_hyperedges,
            _k_core_hyperedges,
        ):
            built, sequence = builder(
                win_df,
                window_start,
                window_end,
                max_hyperedge_size,
                sequence,
            )
            hyperedges.extend(built)

    all_hyperedges = dedupe_hyperedges(hyperedges)
    by_account: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for edge in all_hyperedges:
        for member in edge["members"]:
            by_account[member].append(edge)

    for account_id in list(by_account):
        by_account[account_id] = sorted(
            by_account[account_id],
            key=lambda edge: (-int(edge["size"]), str(edge["kind"])),
        )

    return dict(by_account), all_hyperedges
