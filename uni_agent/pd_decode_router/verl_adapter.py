"""Select a PD replica's decode engine through verl's router protocol."""

from __future__ import annotations

import importlib
from typing import Any

from uni_agent.pd_decode_router.decode_selectors import DecodeCandidate


def _load_class(fqn: str) -> type:
    module_name, _, class_name = fqn.rpartition(".")
    if not module_name or not class_name:
        raise ValueError(f"selector_class must be a fully-qualified class name, got {fqn!r}")
    return getattr(importlib.import_module(module_name), class_name)


class PDDecodeRouter:
    """Adapt a ``select``/``release`` selector to verl's server-balancer API."""

    def __init__(self, servers: dict[str, Any], config: dict[str, Any]) -> None:
        selector_class = config.get("selector_class")
        if not selector_class:
            raise ValueError("PDDecodeRouter requires selector_class in its YAML config")
        selector_kwargs = {key: value for key, value in config.items() if key not in {"router_class", "selector_class"}}
        self._selector = _load_class(str(selector_class))(**selector_kwargs)
        self._servers = dict(servers)
        # 策略按候选下标记账。用同一份顺序构造候选和定位释放目标，
        # 活动请求全部释放后才允许增删实例或替换句柄。
        self._order = list(self._servers)
        # 每条活动预留把一次调用的标识映射到选中的 D 实例。
        self._reservations: dict[str, str] = {}

    def require_acquire_fields(self) -> list[str]:
        return ["prompt_ids", "reservation_id"]

    def require_release_fields(self) -> list[str]:
        return ["request_id", "reservation_id"]

    def acquire_server(
        self,
        request_id: str,
        prompt_ids: list[int] | None = None,
        reservation_id: str | None = None,
    ) -> tuple[str, Any]:
        # request_id 用于把同一会话的多轮请求倾向于送到同一个 D 实例。
        # reservation_id 则标识本次调用。同一会话有并发请求时，每次调用都要单独记账。
        # 兼容调用方省略 reservation_id，此时 request_id 在活动请求中必须唯一。
        identity = reservation_id if reservation_id is not None else request_id
        if identity in self._reservations:
            raise ValueError(f"reservation {identity!r} is already active")
        candidates = [DecodeCandidate(key=key, handle=self._servers[key]) for key in self._order]
        selected = self._selector.select(
            {"routing_key": request_id, "prompt_ids": prompt_ids, "reservation_id": identity},
            candidates,
        )
        server_id = str(getattr(selected, "key", selected))
        if server_id not in self._servers:
            raise RuntimeError(f"selector returned unknown server: {server_id!r}")
        self._reservations[identity] = server_id
        return server_id, self._servers[server_id]

    def release_server(self, server_id: str, request_id: str | None = None, reservation_id: str | None = None) -> None:
        identity = reservation_id if reservation_id is not None else request_id
        if identity is None:
            raise ValueError("release requires reservation_id or a unique request_id")
        reserved_server = self._reservations.get(identity)
        if reserved_server is None:
            return  # 重复或迟到的释放直接返回，避免误扣其他调用的负载。
        if reserved_server != server_id:
            raise ValueError(f"reservation {identity!r} belongs to {reserved_server!r}, not {server_id!r}")
        index = self._order.index(server_id)
        # 按调用标识释放可处理乱序完成。只记请求数的旧策略仍可按候选下标释放。
        release_request = getattr(self._selector, "release_request", None)
        if callable(release_request):
            release_request(index, identity)
        else:
            release = getattr(self._selector, "release", None)
            if callable(release):
                release(index)
        del self._reservations[identity]

    def add_servers(self, servers: dict[str, Any]) -> None:
        replacements = any(key in self._servers and self._servers[key] != handle for key, handle in servers.items())
        # 同 ID、同句柄的重复注册保持原状。真实的成员或句柄变更需要先排空本实例的预留。
        if self._reservations and (replacements or any(key not in self._servers for key in servers)):
            raise RuntimeError("drain active reservations before changing the selector server pool")
        if replacements:
            # 同 ID 换句柄时保留候选位置，同时清除依赖旧 D 进程的前缀缓存记录。
            self.clear_sticky_cache()
        for server_id, handle in servers.items():
            if server_id not in self._servers:
                self._order.append(server_id)
            self._servers[server_id] = handle

    def remove_servers(self, server_ids: list[str]) -> None:
        if self._reservations and any(key in self._servers for key in server_ids):
            raise RuntimeError("drain active reservations before changing the selector server pool")
        for server_id in server_ids:
            self._servers.pop(server_id, None)
            if server_id in self._order:
                self._order.remove(server_id)

    def get_all_servers(self) -> list[str]:
        return list(self._order)

    def get_status(self) -> dict[str, Any]:
        # total_inflight 数调用，零 token 的调用也算一个。pending_prompt_tokens 单独数 token，
        # 不做 token 记账的策略返回 None，以区分统计不可用和当前 token 数为零。
        pending_tokens = getattr(self._selector, "_pending_tokens", None)
        return {
            "selector": type(self._selector).__name__,
            "servers": list(self._order),
            "total_inflight": self.get_total_inflight(),
            "pending_prompt_tokens": (
                sum(int(value) for value in pending_tokens) if isinstance(pending_tokens, list) else None
            ),
            "active_servers": len(self._order),
        }

    def clear_sticky_cache(self) -> dict[str, Any]:
        reset = getattr(self._selector, "reset", None)
        if callable(reset):
            reset()
        return {"cleared_entries": 0, "server_loads": {}}

    def get_total_inflight(self) -> int:
        """Count active calls for every policy, including zero-token requests."""
        return len(self._reservations)
