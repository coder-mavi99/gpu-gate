"""正式模型路由注册表（model_routes.json）。

设计要点：
- 一个请求 model 只能精确映射到一个正式配方；别名必须全局唯一，冲突直接拒绝，
  不按字典顺序猜一个。
- 没有 model_routes.json 时，从 recipes 的 name/alias 推导兼容配置。推导出的别名
  如果冲突同样明确报错（ModelRouteError），不会静默任选。
- 注册表只读/原子写，不碰运行中的容器；UI 改 reasoning 默认值只影响下一次请求。
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable

SUPPORTED_EFFORTS = ("low", "medium", "xhigh")
# 可按路由注入的采样参数（只填客户端没给的键，绝不覆盖显式值）。
SAMPLING_KEYS = (
    "temperature", "top_p", "top_k", "min_p",
    "presence_penalty", "frequency_penalty", "repetition_penalty",
)
_EFFORT_SYNONYMS = {
    "low": "low",
    "medium": "medium",
    "xhigh": "xhigh",
    "x-high": "xhigh",
    "high": "xhigh",
    "max": "xhigh",
    "highest": "xhigh",
}
_DISABLED_WORDS = {"none", "off", "disabled", "false", "no", "0"}


class ModelRouteError(ValueError):
    """注册表非法。消息直接给用户看，必须指出歧义/坏配方。"""


class InvalidModelError(ModelRouteError):
    """请求里的 model 类型/空值非法。"""


class UnknownModelError(ModelRouteError):
    """请求的 model 不在注册表中。"""


class ReasoningError(ValueError):
    """reasoning 参数非法（会映射成 400）。"""

    def __init__(self, message: str, code: str = "invalid_reasoning") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class ReasoningDisabledError(ReasoningError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="reasoning_disabled")


class ReasoningUnsupportedError(ReasoningError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="reasoning_unsupported")


def normalize_effort(
    value: Any, *, field: str = "reasoning_effort", allow_none: bool = False
) -> str | None:
    """规范化档位。类型必须严格是 str；bool/int 不得当作字符串。"""
    if value is None:
        if allow_none:
            return None
        raise ReasoningError(f"{field} 不能为 null", code="invalid_reasoning_type")
    if not isinstance(value, str):
        raise ReasoningError(
            f"{field} 必须是字符串 low/medium/xhigh，收到 {type(value).__name__}",
            code="invalid_reasoning_type",
        )
    raw = value.strip()
    low = raw.lower()
    if low in _DISABLED_WORDS:
        raise ReasoningDisabledError(
            f"不支持关闭思考：{field}={value!r}。允许 low/medium/xhigh")
    if low in _EFFORT_SYNONYMS:
        return _EFFORT_SYNONYMS[low]
    raise ReasoningUnsupportedError(
        f"不支持的 {field}={value!r}；允许 low/medium/xhigh（high/max 会规范到 xhigh）")


def canonical_reasoning(value: Any, *, default: str = "low") -> str:
    if value is None:
        return default
    eff = normalize_effort(value)
    assert eff is not None
    return eff


@dataclass(frozen=True)
class ModelRoute:
    name: str
    recipe: str
    upstream_model: str
    aliases: tuple[str, ...] = ()
    reasoning_effort: str = "low"
    # 客户端没显式给时补上的采样默认值（官方推荐值），见 SAMPLING_KEYS。
    sampling: dict[str, Any] = field(default_factory=dict)
    # 路由级人设：作为第一条 system 消息注入（客户端已有 system 时默认不覆盖）。
    system_prompt: str = ""
    # missing = 只在客户端没给 system 时注入；always = 永远前置到已有 system 前面。
    system_prompt_mode: str = "missing"

    @property
    def tokens(self) -> tuple[str, ...]:
        """所有可用于精确匹配的 id（正式名 + 别名）。"""
        out: list[str] = [self.name]
        for a in self.aliases:
            if a and a not in out:
                out.append(a)
        return tuple(out)

    @property
    def identity_names(self) -> set[str]:
        """上游 /props alias 可能出现的身份字符串。"""
        return {self.name, self.recipe, self.upstream_model, *self.aliases}


def _registry_path(cfg) -> str:
    explicit = (getattr(cfg, "model_routes_file", "") or "").strip()
    if explicit:
        return explicit
    recipes_dir = (cfg.recipes_dir or ".").rstrip("/") or "."
    parent = os.path.dirname(recipes_dir) or "."
    return os.path.join(parent, "model_routes.json")


class ModelRegistry:
    def __init__(
        self,
        path: str,
        models: dict[str, ModelRoute] | None = None,
        default_model: str = "",
        *,
        source: str = "file",
        error: str = "",
    ) -> None:
        self.path = path
        self.models: dict[str, ModelRoute] = dict(models or {})
        self.default_model = default_model
        self.source = source
        self.error = error
        self._tokens: dict[str, str] = {}
        self._reindex()

    def _reindex(self) -> None:
        self._tokens = {}
        for name in sorted(self.models):
            for token in self.models[name].tokens:
                if token in self._tokens:
                    raise ModelRouteError(
                        f"模型/别名 {token!r} 同时属于 {self._tokens[token]!r} 和 {name!r}，歧义拒绝")
                self._tokens[token] = name

    @classmethod
    def load(cls, cfg, recipes) -> "ModelRegistry":
        """严格加载。非法配置抛 ModelRouteError；调用方决定是否降级为 error registry。"""
        path = _registry_path(cfg)
        if not os.path.exists(path):
            return cls._infer(path, cfg, recipes)
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelRouteError(f"读取模型路由配置 {path} 失败: {exc}") from exc
        if not isinstance(data, dict):
            raise ModelRouteError(f"模型路由配置 {path} 顶层必须是 JSON object")
        version = data.get("version", 1)
        if version != 1 or isinstance(version, bool):
            raise ModelRouteError(f"模型路由配置 version={version!r} 不支持（只支持 1）")
        raw_models = data.get("models")
        if not isinstance(raw_models, dict) or not raw_models:
            raise ModelRouteError("模型路由配置 models 必须是非空 object")

        models: dict[str, ModelRoute] = {}
        all_recipes = recipes.load_all()
        claimed: set[str] = set()  # 多个路由共用同一配方时，配方 alias 只归第一个声明者
        for name, raw in raw_models.items():
            if not isinstance(name, str) or not name:
                raise ModelRouteError("models 的 key 必须是非空字符串")
            if not isinstance(raw, dict):
                raise ModelRouteError(f"模型 {name!r} 的配置必须是 object")
            recipe_name = raw.get("recipe") if "recipe" in raw else name
            if not isinstance(recipe_name, str) or not recipe_name:
                raise ModelRouteError(f"模型 {name!r} 的 recipe 必须是非空字符串")
            rec = all_recipes.get(recipe_name)
            if rec is None:
                raise ModelRouteError(f"模型 {name!r} 引用了不存在的配方 {recipe_name!r}")
            upstream = raw.get("upstream_model") if "upstream_model" in raw else (rec.alias or recipe_name)
            if not isinstance(upstream, str) or not upstream:
                raise ModelRouteError(f"模型 {name!r} 的 upstream_model 必须是非空字符串")
            raw_aliases = raw.get("aliases", [])
            if raw_aliases is None:
                raw_aliases = []
            if not isinstance(raw_aliases, list) or any(
                    not isinstance(a, str) or not a for a in raw_aliases):
                raise ModelRouteError(f"模型 {name!r} 的 aliases 必须是非空字符串数组")
            aliases: list[str] = []
            for a in [*raw_aliases, rec.alias]:
                if a and a != name and a not in aliases and a not in claimed:
                    aliases.append(a)
            claimed.update({name, *aliases})
            if "reasoning_effort" in raw and raw["reasoning_effort"] is None:
                raise ModelRouteError(f"模型 {name!r} 的 reasoning_effort 不能为 null")
            try:
                effort = canonical_reasoning(raw.get("reasoning_effort", "low"))
            except ReasoningError as exc:
                raise ModelRouteError(f"模型 {name!r}: {exc}") from exc
            sampling: dict[str, Any] = {}
            raw_sampling = raw.get("sampling", {})
            if raw_sampling is None:
                raw_sampling = {}
            if not isinstance(raw_sampling, dict):
                raise ModelRouteError(f"模型 {name!r} 的 sampling 必须是 object")
            for key in SAMPLING_KEYS:
                if key not in raw_sampling or raw_sampling[key] is None:
                    continue
                value = raw_sampling[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ModelRouteError(
                        f"模型 {name!r} 的 sampling.{key} 必须是数字")
                if key == "top_k":
                    if not (1 <= int(value) <= 64):
                        raise ModelRouteError(
                            f"模型 {name!r} 的 sampling.top_k 必须在 1..64（引擎采样路径上限）")
                    sampling[key] = int(value)
                    continue
                sampling[key] = float(value)
            unknown = set(raw_sampling) - set(SAMPLING_KEYS)
            if unknown:
                raise ModelRouteError(
                    f"模型 {name!r} 的 sampling 含未知键: {sorted(unknown)}")
            system_prompt = raw.get("system_prompt") or ""
            if not isinstance(system_prompt, str):
                raise ModelRouteError(f"模型 {name!r} 的 system_prompt 必须是字符串")
            sp_mode = raw.get("system_prompt_mode") or "missing"
            if sp_mode not in ("missing", "always"):
                raise ModelRouteError(
                    f"模型 {name!r} 的 system_prompt_mode 只能是 missing/always")
            models[name] = ModelRoute(
                name=name, recipe=recipe_name, upstream_model=upstream,
                aliases=tuple(aliases), reasoning_effort=effort,
                sampling=sampling,
                system_prompt=system_prompt, system_prompt_mode=sp_mode)

        registry = cls(path, models, source="file")
        raw_default = data.get("default_model")
        if raw_default is not None and not isinstance(raw_default, str):
            raise ModelRouteError("default_model 必须是字符串")
        if raw_default is None or raw_default == "":
            raw_default = cfg.default_recipe
        if isinstance(raw_default, str) and raw_default:
            try:
                route = registry.resolve(raw_default)
            except ModelRouteError as exc:
                raise ModelRouteError(
                    f"default_model={raw_default!r} 不可用: {exc}") from exc
            registry.default_model = route.name
        elif registry.models:
            registry.default_model = sorted(registry.models)[0]
        else:
            raise ModelRouteError("模型路由配置没有 models")
        return registry

    @classmethod
    def _infer(cls, path: str, cfg, recipes) -> "ModelRegistry":
        all_recipes = recipes.load_all()
        models: dict[str, ModelRoute] = {}
        alias_owner: dict[str, str] = {}
        for name in sorted(all_recipes):
            rec = all_recipes[name]
            aliases: list[str] = []
            if rec.alias and rec.alias != name:
                aliases.append(rec.alias)
            for a in aliases:
                if a in alias_owner:
                    raise ModelRouteError(
                        f"配方别名 {a!r} 同时属于 {alias_owner[a]!r} 和 {name!r}；"
                        "请在 model_routes.json 中显式指定唯一别名")
                alias_owner[a] = name
            models[name] = ModelRoute(
                name=name, recipe=name, upstream_model=rec.alias or name,
                aliases=tuple(aliases), reasoning_effort="low")
        if not models:
            return cls(path, {}, "", source="inferred", error="没有可用配方")
        registry = cls(path, models, source="inferred")
        default = ""
        if cfg.default_recipe in models:
            default = cfg.default_recipe
        else:
            try:
                default = registry.resolve(cfg.default_recipe).name
            except ModelRouteError:
                default = sorted(models)[0]
        registry.default_model = default
        return registry

    @classmethod
    def load_safe(cls, cfg, recipes) -> "ModelRegistry":
        """给 Scheduler 用：坏配置不阻塞启动，但保留 error 并拒绝路由。"""
        path = _registry_path(cfg)
        try:
            return cls.load(cfg, recipes)
        except Exception as exc:  # noqa: BLE001
            return cls(path, {}, "", source="invalid", error=str(exc))

    # ---------------- 查询 ----------------

    @property
    def ok(self) -> bool:
        return not self.error and bool(self.models)

    def routes(self) -> list[ModelRoute]:
        return [self.models[n] for n in sorted(self.models)]

    def resolve(self, model: Any) -> ModelRoute:
        if model is None:
            if not self.default_model or self.default_model not in self.models:
                raise InvalidModelError("请求缺少 model，且没有可用的 default_model")
            return self.models[self.default_model]
        if not isinstance(model, str):
            raise InvalidModelError(
                f"model 必须是字符串，收到 {type(model).__name__}")
        if not model:
            raise InvalidModelError("model 不能为空字符串")
        name = self._tokens.get(model)
        if name is None:
            raise UnknownModelError(f"未知模型: {model!r}")
        return self.models[name]

    def route_for_recipe(self, recipe: str) -> ModelRoute | None:
        for r in self.models.values():
            if r.recipe == recipe:
                return r
        return None

    def default_recipe(self) -> str:
        if self.default_model in self.models:
            return self.models[self.default_model].recipe
        return ""

    def protected_recipes(self) -> set[str]:
        out = {r.recipe for r in self.models.values()}
        if self.default_model in self.models:
            out.add(self.models[self.default_model].recipe)
        return out

    def models_payload(self) -> dict[str, Any]:
        data: list[dict[str, Any]] = []
        for route in self.routes():
            data.append({
                "id": route.name,
                "object": "model",
                "created": 0,
                "owned_by": "gpu-gate",
                "recipe": route.recipe,
                "upstream_model": route.upstream_model,
                "aliases": list(route.aliases),
                "reasoning_effort": route.reasoning_effort,
                "system_prompt": route.system_prompt,
                "system_prompt_mode": route.system_prompt_mode,
            })
        return {
            "object": "list",
            "data": data,
            "default_model": self.default_model,
        }

    # ---------------- 持久化 ----------------

    def set_reasoning(self, model: str, value: Any) -> ModelRoute:
        route = self.resolve(model)
        effort = canonical_reasoning(value)
        old_route = self.models[route.name]
        new_route = replace(route, reasoning_effort=effort)
        self.models[route.name] = new_route
        try:
            self.save()
        except Exception:
            self.models[route.name] = old_route
            raise
        return new_route

    def set_system_prompt(self, model: str, text: str, mode: str = "missing") -> ModelRoute:
        route = self.resolve(model)
        if not isinstance(text, str):
            raise ModelRouteError("system_prompt 必须是字符串")
        if mode not in ("missing", "always"):
            raise ModelRouteError("system_prompt_mode 只能是 missing/always")
        old_route = self.models[route.name]
        new_route = replace(route, system_prompt=text, system_prompt_mode=mode)
        self.models[route.name] = new_route
        try:
            self.save()
        except Exception:
            self.models[route.name] = old_route
            raise
        return new_route

    def save(self) -> None:
        if self.error:
            raise ModelRouteError(f"注册表处于错误状态，拒绝写入: {self.error}")
        payload = {
            "version": 1,
            "default_model": self.default_model,
            "models": {
                r.name: {
                    "recipe": r.recipe,
                    "upstream_model": r.upstream_model,
                    "aliases": list(r.aliases),
                    "reasoning_effort": r.reasoning_effort,
                    **({"sampling": r.sampling} if r.sampling else {}),
                    **({"system_prompt": r.system_prompt} if r.system_prompt else {}),
                    **({"system_prompt_mode": r.system_prompt_mode}
                       if r.system_prompt and r.system_prompt_mode != "missing" else {}),
                }
                for r in self.routes()
            },
        }
        parent = os.path.dirname(self.path) or "."
        os.makedirs(parent, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".model_routes.", suffix=".tmp", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)


def registry_error_payload(exc: Exception) -> dict[str, Any]:
    return {"error": {
        "message": f"模型路由注册表不可用: {exc}",
        "type": "server_error",
        "code": "model_registry_error",
        "param": None,
    }}
