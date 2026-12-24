from collections import defaultdict
from dataclasses import dataclass, field
from threading import Lock

DEFAULT_LATENCY_BUCKETS: tuple[float, ...] = (
    0.01,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
)


def _escape_label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(labels: tuple[tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    pairs = [f'{key}="{_escape_label_value(val)}"' for key, val in labels]
    return "{" + ",".join(pairs) + "}"


@dataclass(slots=True)
class _HistogramState:
    buckets: tuple[float, ...]
    counts: list[int] = field(default_factory=list)
    total_count: int = 0
    total_sum: float = 0.0

    def __post_init__(self) -> None:
        if not self.counts:
            self.counts = [0] * len(self.buckets)

    def observe(self, value: float) -> None:
        for idx, bound in enumerate(self.buckets):
            if value <= bound:
                self.counts[idx] += 1
        self.total_count += 1
        self.total_sum += value


class GatewayMetrics:
    """Thread-safe Prometheus-format metrics registry for Nexus AI Gateway.

    Uses only bounded, low-cardinality labels (never ``api_key_id``,
    ``request_id``, raw URLs, or prompt content).
    """

    def __init__(
        self,
        latency_buckets: tuple[float, ...] = DEFAULT_LATENCY_BUCKETS,
    ) -> None:
        self._lock = Lock()
        self._latency_buckets = latency_buckets
        self._counters: dict[str, dict[tuple[tuple[str, str], ...], int]] = defaultdict(
            dict
        )
        self._histograms: dict[
            str,
            dict[tuple[tuple[str, str], ...], _HistogramState],
        ] = defaultdict(dict)
        self._metric_help: dict[str, tuple[str, str]] = {
            "nexus_requests_total": ("counter", "Total HTTP requests handled."),
            "nexus_request_duration_seconds": (
                "histogram",
                "HTTP request duration in seconds.",
            ),
            "nexus_provider_latency_seconds": (
                "histogram",
                "Upstream provider call latency in seconds.",
            ),
            "nexus_model_selections_total": (
                "counter",
                "Total models selected by the router.",
            ),
            "nexus_tokens_total": (
                "counter",
                "Total prompt and completion tokens processed.",
            ),
            "nexus_estimated_cost_micro_usd_total": (
                "counter",
                "Total estimated spend in integer micro-USD.",
            ),
            "nexus_rate_limit_rejections_total": (
                "counter",
                "Total requests rejected by rate limiting.",
            ),
            "nexus_provider_failures_total": (
                "counter",
                "Total failed upstream provider attempts.",
            ),
            "nexus_provider_retries_total": (
                "counter",
                "Total retry attempts across deployments.",
            ),
            "nexus_provider_failovers_total": (
                "counter",
                "Total failovers between provider deployments.",
            ),
            "nexus_guardrail_decisions_total": (
                "counter",
                "Total guardrail decisions emitted.",
            ),
        }

    def inc_counter(
        self,
        name: str,
        labels: dict[str, str],
        amount: int = 1,
    ) -> None:
        if amount < 0:
            raise ValueError("Counter increment must not be negative.")
        label_key = tuple(sorted(labels.items()))
        with self._lock:
            series = self._counters[name]
            series[label_key] = series.get(label_key, 0) + amount

    def observe_histogram(
        self,
        name: str,
        labels: dict[str, str],
        value: float,
    ) -> None:
        if value < 0:
            raise ValueError("Histogram observation must not be negative.")
        label_key = tuple(sorted(labels.items()))
        with self._lock:
            series = self._histograms[name]
            state = series.get(label_key)
            if state is None:
                state = _HistogramState(buckets=self._latency_buckets)
                series[label_key] = state
            state.observe(value)

    def record_http_request(
        self,
        *,
        method: str,
        route: str,
        status_code: int,
        duration_seconds: float,
    ) -> None:
        self.inc_counter(
            "nexus_requests_total",
            {"method": method, "route": route, "status_code": str(status_code)},
        )
        self.observe_histogram(
            "nexus_request_duration_seconds",
            {"method": method, "route": route},
            duration_seconds,
        )

    def record_provider_call(
        self,
        *,
        provider: str,
        model_id: str,
        latency_seconds: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_micro_usd: int = 0,
    ) -> None:
        self.observe_histogram(
            "nexus_provider_latency_seconds",
            {"provider": provider, "model_id": model_id},
            latency_seconds,
        )
        if prompt_tokens:
            self.inc_counter(
                "nexus_tokens_total",
                {"provider": provider, "model_id": model_id, "kind": "prompt"},
                prompt_tokens,
            )
        if completion_tokens:
            self.inc_counter(
                "nexus_tokens_total",
                {
                    "provider": provider,
                    "model_id": model_id,
                    "kind": "completion",
                },
                completion_tokens,
            )
        if cost_micro_usd:
            self.inc_counter(
                "nexus_estimated_cost_micro_usd_total",
                {"provider": provider, "model_id": model_id},
                cost_micro_usd,
            )

    def record_model_selection(
        self,
        *,
        model_id: str,
        tier: str,
        routing_mode: str,
    ) -> None:
        self.inc_counter(
            "nexus_model_selections_total",
            {"model_id": model_id, "tier": tier, "routing_mode": routing_mode},
        )

    def record_rate_limit_rejection(self, *, mode: str) -> None:
        self.inc_counter("nexus_rate_limit_rejections_total", {"mode": mode})

    def record_provider_failure(self, *, provider: str, outcome: str) -> None:
        self.inc_counter(
            "nexus_provider_failures_total",
            {"provider": provider, "outcome": outcome},
        )

    def record_provider_retry(self, *, provider: str, deployment_id: str) -> None:
        self.inc_counter(
            "nexus_provider_retries_total",
            {"provider": provider, "deployment_id": deployment_id},
        )

    def record_provider_failover(
        self,
        *,
        model_id: str,
        from_provider: str,
        to_provider: str,
    ) -> None:
        self.inc_counter(
            "nexus_provider_failovers_total",
            {
                "model_id": model_id,
                "from_provider": from_provider,
                "to_provider": to_provider,
            },
        )

    def record_guardrail_decision(
        self,
        *,
        stage: str,
        category: str,
        action: str,
    ) -> None:
        self.inc_counter(
            "nexus_guardrail_decisions_total",
            {"stage": stage, "category": category, "action": action},
        )

    def render_prometheus(self) -> str:
        """Render all recorded metrics in Prometheus text exposition format."""

        lines: list[str] = []
        with self._lock:
            for name, (metric_type, help_text) in sorted(self._metric_help.items()):
                if metric_type == "counter":
                    series = self._counters.get(name)
                    if not series:
                        continue
                    lines.append(f"# HELP {name} {help_text}")
                    lines.append(f"# TYPE {name} counter")
                    for label_key, value in sorted(series.items()):
                        lines.append(f"{name}{_format_labels(label_key)} {value}")
                else:
                    hist_series = self._histograms.get(name)
                    if not hist_series:
                        continue
                    lines.append(f"# HELP {name} {help_text}")
                    lines.append(f"# TYPE {name} histogram")
                    for label_key, state in sorted(hist_series.items()):
                        for bound, count in zip(
                            state.buckets,
                            state.counts,
                            strict=True,
                        ):
                            bucket_labels = tuple(
                                sorted((*label_key, ("le", str(bound))))
                            )
                            lines.append(
                                f"{name}_bucket{_format_labels(bucket_labels)} {count}"
                            )
                        inf_labels = tuple(sorted((*label_key, ("le", "+Inf"))))
                        lines.append(
                            f"{name}_bucket{_format_labels(inf_labels)} "
                            f"{state.total_count}"
                        )
                        lines.append(
                            f"{name}_sum{_format_labels(label_key)} "
                            f"{state.total_sum:.6f}"
                        )
                        lines.append(
                            f"{name}_count{_format_labels(label_key)} "
                            f"{state.total_count}"
                        )

        return "\n".join(lines) + ("\n" if lines else "")
