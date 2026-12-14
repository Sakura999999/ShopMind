"""Peak public rates in USD nanos per token, verified 2026-12-08.

https://api-docs.deepseek.com/quick_start/pricing/
"""

PEAK_RATES = {
    "deepseek-flash": (300, 6, 1200),
    "deepseek-v4.1-flash-1017": (300, 6, 1200),
    "deepseek-v4-flash": (300, 6, 1200),
    "deepseek-v4-flash-vision-exp": (300, 6, 1200),
    "deepseek-v4-pro": (1320, 44, 3960),
    "deepseek-v4-pro-0813": (1320, 44, 3960),
}
PRICE_VERSION = "deepseek-public-peak-2026-12-08"


def annotate_email_cost(trace, provider_host):
    """Attach the estimate at call time so future prices do not rewrite history."""
    for call in trace["llm_calls"]:
        if provider_host != "api.deepseek.com":
            continue
        rates = PEAK_RATES.get(call["model"].lower())
        counts = (call.get("input_tokens"), call.get("cache_read_input_tokens"), call.get("output_tokens"))
        # DeepSeek Messages reports uncached input, cache reads, and no billable cache writes.
        if not rates or call.get("cache_creation_input_tokens") not in (None, 0):
            continue
        if any(count is None for count in counts):
            continue
        call["estimated_cost_usd_nanos"] = sum(count * rate for count, rate in zip(counts, rates))
        call["price_version"] = PRICE_VERSION
