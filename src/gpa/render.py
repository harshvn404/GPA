import json
import sys


class AnswerStreamPrinter:
    """Extracts and prints the JSON `answer` string value from streamed text."""

    def __init__(self, stream=None):
        self.stream = stream or sys.stdout
        self._buffer = ""
        self._started = False
        self._done = False

    @property
    def started(self) -> bool:
        return self._started

    def feed(self, text: str) -> None:
        if self._done or not text:
            return
        self._buffer += text
        if not self._started:
            key = '"answer"'
            idx = self._buffer.find(key)
            if idx == -1:
                # keep tail in case key is split across chunks
                keep = len(key) - 1
                if len(self._buffer) > keep:
                    self._buffer = self._buffer[-keep:]
                return
            rest = self._buffer[idx + len(key):]
            colon = rest.find(":")
            if colon == -1:
                self._buffer = self._buffer[idx:]
                return
            rest = rest[colon + 1 :].lstrip()
            if not rest:
                self._buffer = self._buffer[idx:]
                return
            if rest[0] != '"':
                return
            self._started = True
            self._buffer = rest[1:]  # after opening quote

        self._emit_string_chars()

    def _emit_string_chars(self) -> None:
        out = []
        i = 0
        while i < len(self._buffer):
            ch = self._buffer[i]
            if ch == '"':
                self._flush(out)
                self._done = True
                self._buffer = ""
                return
            if ch == "\\":
                if i + 1 >= len(self._buffer):
                    break  # wait for more
                esc = self._buffer[i + 1]
                if esc in '"\\/':
                    out.append(esc)
                    i += 2
                    continue
                if esc in "bfnrt":
                    out.append({"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}[esc])
                    i += 2
                    continue
                if esc == "u":
                    if i + 6 > len(self._buffer):
                        break  # wait for more
                    hexpart = self._buffer[i + 2 : i + 6]
                    try:
                        out.append(chr(int(hexpart, 16)))
                        i += 6
                        continue
                    except ValueError:
                        out.append("\\u" + hexpart)
                        i += 6
                        continue
                # unknown escape, keep char
                out.append(esc)
                i += 2
                continue
            out.append(ch)
            i += 1

        self._buffer = self._buffer[i:]
        self._flush(out)

    def _flush(self, chars: list[str]) -> None:
        if not chars:
            return
        self.stream.write("".join(chars))
        self.stream.flush()

    def finish(self) -> None:
        if self._started and not self._done:
            # best effort: nothing more to do
            self._done = True
