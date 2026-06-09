"""Build-time patch for MLAgentBench's MLAgentBench/LLM.py.

Two fixes inside complete_text_openai (the OpenAI-compatible path):

1. Routing: the original sends any model NOT starting with gpt-3.5/gpt-4 to
   the legacy openai.Completion endpoint. SambaNova (MiniMax-M2.7) is
   chat-only, so we force ChatCompletion for every model.
2. Timing: emit a parseable per-call record to stdout (captured into run.log):
       [llm-timing] model=... req_time=... in_tok=... out_tok=... tok_per_s=...

Surgical: only the if/else branch is replaced, so the surrounding
@tenacity.retry decorator and log_to_file call are preserved. Idempotent.

Usage: python patch_mlab_llm.py /path/to/MLAgentBench/LLM.py
"""

import re
import sys

MARKER = "[llm-timing]"

# matches from the routing `if` down to the legacy-completion branch body
PATTERN = re.compile(
    r'    if model\.startswith\("gpt-3\.5"\).*?'
    r'completion = response\["choices"\]\[0\]\["text"\]\n',
    re.DOTALL,
)

NEW = (
    '    messages = [{"role": "user", "content": prompt}]\n'
    "    import time as _mlab_t\n"
    "    _mlab_t0 = _mlab_t.time()\n"
    "    response = openai.ChatCompletion.create("
    '**{"messages": messages, **raw_request})\n'
    "    _mlab_rt = _mlab_t.time() - _mlab_t0\n"
    '    completion = response["choices"][0]["message"]["content"]\n'
    "    try:\n"
    '        _mlab_in = response["usage"]["prompt_tokens"]\n'
    '        _mlab_out = response["usage"]["completion_tokens"]\n'
    "    except Exception:\n"
    "        _mlab_in = _mlab_out = 0\n"
    "    _mlab_tps = (_mlab_out / _mlab_rt) if _mlab_rt else 0\n"
    '    print(f"[llm-timing] model={model} req_time={_mlab_rt:.3f} "\n'
    '          f"in_tok={_mlab_in} out_tok={_mlab_out} "\n'
    '          f"tok_per_s={_mlab_tps:.1f}", flush=True)\n'
)


def main() -> None:
    path = sys.argv[1]
    src = open(path).read()
    if MARKER in src:
        print(f"[patch_mlab_llm] already patched: {path}")
        return
    src2, n = PATTERN.subn(NEW, src, count=1)
    if n != 1:
        raise SystemExit(f"[patch_mlab_llm] anchor not found in {path}")
    open(path, "w").write(src2)
    print(f"[patch_mlab_llm] patched {path}")


if __name__ == "__main__":
    main()
