"""Build-time patch: log per-call LLM timing + token counts in AIDE.

AIDE's backend dispatcher computes (req_time, in_tokens, out_tokens) for
every model call but discards them. This injects a logger.info line right
after the query so each call emits a parseable record into aide.log:

    [llm-timing] call_type=codegen|feedback provider=... model=...
    req_time=... in_tok=... out_tok=... tok_per_s=...

call_type is derived from func_spec: feedback calls pass a func_spec (the
review/function-calling step), codegen calls do not. Idempotent. Run inside
the agent conda env at image build time.
"""

import os

import aide

TARGET = os.path.join(
    os.path.dirname(aide.__file__), "backend", "__init__.py"
)
ANCHOR = '    logger.info(f"response: {output}", extra={"verbose": True})\n'
INJECT = (
    '    _ct = "feedback" if func_spec is not None else "codegen"\n'
    '    _tps = (out_tok_count / req_time) if req_time else 0\n'
    '    logger.info(\n'
    '        f"[llm-timing] call_type={_ct} provider={provider} "\n'
    '        f"model={model} req_time={req_time:.3f} "\n'
    '        f"in_tok={in_tok_count} out_tok={out_tok_count} "\n'
    '        f"tok_per_s={_tps:.1f}"\n'
    '    )\n'
)
MARKER = "[llm-timing]"


def main() -> None:
    src = open(TARGET).read()
    if MARKER in src:
        print(f"[patch_backend_timing] already patched: {TARGET}")
        return
    if ANCHOR not in src:
        raise SystemExit(f"[patch_backend_timing] anchor missing: {TARGET}")
    src = src.replace(ANCHOR, INJECT + ANCHOR, 1)
    open(TARGET, "w").write(src)
    print(f"[patch_backend_timing] patched {TARGET}")


if __name__ == "__main__":
    main()
