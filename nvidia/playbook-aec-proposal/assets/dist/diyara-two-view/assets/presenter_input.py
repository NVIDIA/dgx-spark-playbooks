"""Command suggestions and the attended presenter's optional local chat channel."""
import json
import sys
import time

from prompt_toolkit import PromptSession
from prompt_toolkit.auto_suggest import AutoSuggest, Suggestion
from prompt_toolkit.key_binding import KeyBindings


HEALTH = "Initiate Health"
WORKFLOW = "run AEC RFP workflow"
CLEAN = "clean slate"


class NextCommand(AutoSuggest):
    def __init__(self, phrase):
        self.phrase = phrase

    def get_suggestion(self, buffer, document):
        text = document.text
        if document.cursor_position == len(text) and len(text) < len(self.phrase) and self.phrase.casefold().startswith(text.casefold()):
            return Suggestion(self.phrase[len(text):])
        return None


def channel_state(channel, phase, detail=""):
    if channel is not None:
        temp = channel / "state.tmp"
        temp.write_text(json.dumps({"phase": phase, "detail": detail}), encoding="utf-8")
        temp.replace(channel / "state.json")


class CommandPrompt:
    def __init__(self):
        self.terminal = sys.stdin.isatty() and sys.stdout.isatty()
        if self.terminal:
            keys = KeyBindings()

            @keys.add("tab")
            def accept(event):
                buffer = event.current_buffer
                if buffer.suggestion:
                    buffer.insert_text(buffer.suggestion.text)

            self.session = PromptSession(key_bindings=keys)

    def read(self, ready, channel=None, complete=False):
        if channel is not None and (ready or complete):
            # The originating Hermes chat owns input. The progress console can stay
            # behind the CAD windows while the operator submits the command there.
            while not (channel / ("clean.request" if complete else "run.request")).exists():
                if complete and (channel/"next.request").exists():return HEALTH
                time.sleep(0.2)
            return CLEAN if complete else WORKFLOW
        phrase = CLEAN if complete else WORKFLOW if ready else HEALTH
        if not self.terminal:
            return input("aec-present > ")
        return self.session.prompt("aec-present › ", auto_suggest=NextCommand(phrase))
