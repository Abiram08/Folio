"""Citation checks for answers, shared by the streaming and non-streaming paths.

The model cites passages as [1], [2]... Only ids of passages that were actually retrieved are
kept, and an answer that cites nothing is replaced by "I don't know".
"""
import re

IDK = "I don't know. Your PDFs don't say."
_MARKER = re.compile(r"\[(\d+)\]")


def clean_answer(text: str, n_passages: int) -> tuple[str, list[int]]:
    used: list[int] = []

    def keep(m: re.Match) -> str:
        n = int(m.group(1))
        if 1 <= n <= n_passages:
            if n not in used:
                used.append(n)
            return m.group(0)
        return ""

    text = _MARKER.sub(keep, text)
    text = re.sub(r"[ \t]+([.,;:])", r"\1", text).strip()
    if not used or text.startswith("I don't know"):
        return IDK, []
    return text, used


class CitationStreamer:
    """Filters a token stream the same way as clean_answer, without waiting for the end.

    Text is held back until the first valid citation appears (most answers cite in their first
    sentence), so an uncited answer never reaches the user: it becomes IDK instead. After that,
    tokens pass straight through and invalid markers are dropped as they complete.
    """

    def __init__(self, n_passages: int):
        self.n = n_passages
        self.released = False
        self.held = ""      # text before the first valid citation
        self.pending = ""   # a marker being read, e.g. "[1"
        self.ws = ""        # trailing spaces, held so "word [9]." can become "word."
        self.dropped = False
        self.used: list[int] = []

    def _out(self, s: str) -> str:
        if not s:
            return ""
        s, self.ws, self.dropped = self.ws + s, "", False
        if self.released:
            return s
        self.held += s
        return ""

    def _close_marker(self) -> str:
        m = _MARKER.fullmatch(self.pending)
        marker, self.pending = self.pending, ""
        if not m:
            return self._out(marker)  # "[abc" or similar: ordinary text
        n = int(m.group(1))
        if not 1 <= n <= self.n:
            self.dropped = True        # invalid citation: drop it, keep the spaces before it pending
            return ""
        if n not in self.used:
            self.used.append(n)
        marker, self.ws, self.dropped = self.ws + marker, "", False
        if not self.released:
            if self.held.lstrip().startswith("I don't know"):
                self.held += marker
                return ""
            self.released = True
            out, self.held = self.held + marker, ""
            return out
        return marker

    def feed(self, delta: str) -> str:
        out = []
        for ch in delta:
            if self.pending:
                self.pending += ch
                if ch == "]":
                    out.append(self._close_marker())
                elif not ch.isdigit() or len(self.pending) > 5:
                    out.append(self._out(self.pending))
                    self.pending = ""
            elif ch == "[":
                self.pending = "["
            elif ch in " 	":
                self.ws += ch
            elif ch in ".,;:" and self.dropped:
                self.ws = ""
                out.append(self._out(ch))
            else:
                out.append(self._out(ch))
        return "".join(out)

    def finish(self) -> str:
        tail = self._out(self.pending) if self.pending else ""
        self.pending = ""
        self.ws = ""
        if not self.released:
            return IDK
        return tail
