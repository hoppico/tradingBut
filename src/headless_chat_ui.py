"""
headless_chat_ui — Local chat UI used when Telegram is unavailable.

Responsibilities
~~~~~~~~~~~~~~~~
* Mirror outbound Telegram-style bot messages into a simple desktop chat UI.
* Persist both bot messages and local user commands to `chats/` with timestamps.
* Reuse the existing Telegram command handlers through lightweight local
  update/context shims so headless mode stays operationally consistent.
"""

import asyncio
import html
import os
import queue
import re
import threading
from dataclasses import dataclass
from datetime import datetime
from types import SimpleNamespace
import sys
import tkinter.font as tkfont

from src.logger import logger

try:
    import tkinter as tk
    from tkinter import ttk
except Exception:
    tk = None
    ttk = None


@dataclass(frozen=True)
class ChatTranscriptEntry:
    """One persisted chat event for the local headless transcript."""

    timestamp: str
    sender: str
    raw_text: str
    display_text: str
    parse_mode: str | None = None


class ChatTranscriptStore:
    """Append bot/user chat events to a daily transcript file."""

    def __init__(self, base_dir):
        self.directory = os.path.join(base_dir, "chats")
        self._write_lock = threading.Lock()
        os.makedirs(self.directory, exist_ok=True)

    def append(self, sender, text, parse_mode=None):
        now = datetime.now()
        raw_text = str(text or "")
        entry = ChatTranscriptEntry(
            timestamp=now.strftime("%Y-%m-%d %H:%M:%S"),
            sender=str(sender or "BOT").upper(),
            raw_text=raw_text,
            display_text=_render_display_text(raw_text, parse_mode=parse_mode),
            parse_mode=parse_mode,
        )
        transcript_path = os.path.join(self.directory, f"chat_{now:%Y-%m-%d}.txt")
        header = f"[{entry.timestamp}] {entry.sender}"
        if parse_mode:
            header += f" [{parse_mode}]"
        block = f"{header}\n{entry.raw_text.rstrip()}\n\n"
        with self._write_lock:
            with open(transcript_path, "a", encoding="utf-8") as handle:
                handle.write(block)
        return entry


def _render_display_text(text, parse_mode=None):
    """Render Telegram payloads into readable local-chat text."""
    rendered = str(text or "")
    mode = str(parse_mode or "").upper()
    if mode == "HTML":
        rendered = re.sub(r"(?i)<br\s*/?>", "\n", rendered)
        rendered = re.sub(r"(?i)</p\s*>", "\n", rendered)
        rendered = re.sub(r"<[^>]+>", "", rendered)
        return html.unescape(rendered)

    if mode.startswith("MARKDOWN"):
        rendered = re.sub(r"`([^`]*)`", r"\1", rendered)
        rendered = re.sub(r"\*([^*]+)\*", r"\1", rendered)
        rendered = re.sub(r"_([^_]+)_", r"\1", rendered)
    return rendered

class ThreadedHeadlessChatWindow:
            """Simple Tk chat form with a transcript list and command box.

            Implementation detail: each message is rendered as a small Frame inserted
            into the Text widget with `window_create`. The frame contains a header
            Label (no indent) and a wrapped body Label indented by pixel padding so
            wrapped lines visually align under the body start.
            """

            def __init__(self, command_callback):
                self._command_callback = command_callback
                self._queue = queue.Queue()
                self._thread = None
                self._started = threading.Event()
                self._closed = threading.Event()
                self._root = None
                self._listbox = None
                self._entry_var = None
                self._entry_counter = 0
                self._message_frames = []

            def start(self):
                if tk is None:
                    raise RuntimeError("tkinter is not available in this Python environment.")
                if self._thread and self._thread.is_alive():
                    return True
                self._thread = threading.Thread(
                    target=self._run,
                    name="tradebot-headless-chat-ui",
                    daemon=True,
                )
                self._thread.start()
                if not self._started.wait(timeout=5):
                    raise RuntimeError("Headless chat window did not start in time.")
                return True

            def stop(self):
                if self._closed.is_set() or self._root is None:
                    return
                self._queue.put(("__close__", None))

            def post_entry(self, entry):
                if self._closed.is_set():
                    return
                self._queue.put(("entry", entry))

            def _run(self):
                root = tk.Tk()
                root.title("TradeBot Headless Chat")
                root.geometry("1000x640")
                root.minsize(760, 480)
                root.configure(bg="#f2efe7")
                root.protocol("WM_DELETE_WINDOW", self._on_close)

                container = ttk.Frame(root, padding=12) if ttk is not None else tk.Frame(root)
                container.pack(fill="both", expand=True)

                header = ttk.Label(
                    container,
                    text="Telegram Mirror (Headless Mode)",
                    font=("Segoe UI Semibold", 13),
                ) if ttk is not None else tk.Label(
                    container,
                    text="Telegram Mirror (Headless Mode)",
                    font=("Segoe UI Semibold", 13),
                )
                header.pack(anchor="w", pady=(0, 8))

                transcript_frame = ttk.Frame(container) if ttk is not None else tk.Frame(container)
                transcript_frame.pack(fill="both", expand=True)

                scrollbar = ttk.Scrollbar(transcript_frame, orient="vertical") if ttk is not None else tk.Scrollbar(transcript_frame, orient="vertical")
                scrollbar.pack(side="right", fill="y")

                # Choose an emoji-capable font when available so emojis render correctly
                try:
                    available = set(tkfont.families())
                except Exception:
                    available = set()
                preferred = [
                    "Segoe UI Emoji",
                    "Segoe UI Symbol",
                    "Noto Color Emoji",
                    "Apple Color Emoji",
                    "Segoe UI",
                    "Consolas",
                    "DejaVu Sans",
                ]
                font_name = next((f for f in preferred if f in available), None) or "TkDefaultFont"
                text_font = (font_name, 10)

                text_widget = tk.Text(
                    transcript_frame,
                    font=text_font,
                    wrap="word",
                    yscrollcommand=scrollbar.set,
                    bg="#fffdf8",
                    fg="#1f2430",
                    highlightthickness=1,
                    relief="solid",
                )
                text_widget.pack(side="left", fill="both", expand=True)
                # Keep references to message frames so we can recompute wraplength
                # on resize. Bind configure to update message body wraplengths.
                def _on_text_configure(event, _self=self):
                    try:
                        w = event.width
                        for frame_info in _self._message_frames:
                            body_label = frame_info.get("body")
                            indent = frame_info.get("indent", 0)
                            try:
                                body_label.config(wraplength=max(20, w - indent - 24))
                            except Exception:
                                pass
                    except Exception:
                        pass

                text_widget.bind("<Configure>", _on_text_configure)

                # Bind mouse wheel to scroll the text widget even when it doesn't
                # have focus. We bind on <Enter> and unbind on <Leave> so other
                # widgets are unaffected.
                def _on_mousewheel(event):
                    try:
                        if sys.platform.startswith("win"):
                            # On Windows, event.delta is multiple of 120
                            delta = -1 * (event.delta // 120)
                        elif sys.platform == "darwin":
                            delta = -1 * event.delta
                        else:
                            # For X11, use Button-4 / Button-5 events instead
                            delta = 0
                    except Exception:
                        delta = 0
                    if delta:
                        try:
                            text_widget.yview_scroll(int(delta), "units")
                        except Exception:
                            pass
                    return "break"

                def _on_enter(e):
                    try:
                        text_widget.bind_all("<MouseWheel>", _on_mousewheel)
                    except Exception:
                        pass

                def _on_leave(e):
                    try:
                        text_widget.unbind_all("<MouseWheel>")
                    except Exception:
                        pass

                text_widget.bind("<Enter>", _on_enter)
                text_widget.bind("<Leave>", _on_leave)
                text_widget.config(state="disabled")
                scrollbar.config(command=text_widget.yview)

                hint = ttk.Label(
                    container,
                    text="Type Telegram-style commands below: /help, /status, /start, /stop, /test",
                    font=("Segoe UI", 9),
                ) if ttk is not None else tk.Label(
                    container,
                    text="Type Telegram-style commands below: /help, /status, /start, /stop, /test",
                    font=("Segoe UI", 9),
                )
                hint.pack(anchor="w", pady=(8, 6))

                composer = ttk.Frame(container) if ttk is not None else tk.Frame(container)
                composer.pack(fill="x")

                entry_var = tk.StringVar()
                entry = ttk.Entry(composer, textvariable=entry_var, font=("Consolas", 10)) if ttk is not None else tk.Entry(
                    composer,
                    textvariable=entry_var,
                    font=("Consolas", 10),
                )
                entry.pack(side="left", fill="x", expand=True)
                entry.bind("<Return>", self._on_submit)

                send_button = ttk.Button(composer, text="Send", command=self._submit_current_text) if ttk is not None else tk.Button(
                    composer,
                    text="Send",
                    command=self._submit_current_text,
                )
                send_button.pack(side="left", padx=(8, 0))

                self._root = root
                self._text_widget = text_widget
                self._entry_var = entry_var
                self._started.set()
                entry.focus_set()
                root.after(100, self._drain_queue)
                root.mainloop()
                self._closed.set()

            def _append_entry(self, entry):
                if self._text_widget is None:
                    return
                display_text = entry.display_text or ""
                timestamp = entry.timestamp.split(" ")[-1]
                prefix = f"[{timestamp}] {entry.sender}:"
                try:
                    self._text_widget.config(state="normal")

                    # Create a small frame containing the header label (no indent)
                    # and a wrapped body label that we indent using frame padding.
                    try:
                        self._text_widget.update_idletasks()
                        text_w = max(200, self._text_widget.winfo_width())
                    except Exception:
                        text_w = 600

                    try:
                        f = tkfont.Font(font=self._text_widget['font'])
                        indent_px = f.measure(prefix + " ")
                    except Exception:
                        indent_px = 24

                    msg_frame = tk.Frame(self._text_widget, bg=self._text_widget['bg'])
                    try:
                        header_label = tk.Label(
                            msg_frame,
                            text=prefix,
                            font=self._text_widget['font'],
                            bg=self._text_widget['bg'],
                            anchor='w',
                            justify='left',
                        )
                    except Exception:
                        header_label = tk.Label(msg_frame, text=prefix, bg=self._text_widget['bg'])
                    header_label.pack(anchor='w')

                    try:
                        body_label = tk.Label(
                            msg_frame,
                            text=display_text,
                            font=self._text_widget['font'],
                            bg=self._text_widget['bg'],
                            anchor='w',
                            justify='left',
                            wraplength=max(80, text_w - indent_px - 24),
                        )
                    except Exception:
                        body_label = tk.Label(msg_frame, text=display_text, bg=self._text_widget['bg'])
                    body_label.pack(anchor='w', padx=(indent_px, 0))

                    # Determine if the view is currently scrolled to the bottom.
                    # Be tolerant of platform differences: when the content fits the
                    # viewport or the widget is empty some platforms may report
                    # identical or zero ranges. Treat those as 'at bottom' too so the
                    # initial behaviour autoscrolls.
                    try:
                        y0, y1 = self._text_widget.yview()
                        # Use a tolerant threshold so small fractional differences on
                        # Windows do not prevent autoscroll when the view is visually
                        # at the bottom.
                        threshold = 0.95
                        at_bottom = (
                            (y1 >= threshold)
                            or (abs(y1 - y0) < 1e-6)
                            or (y1 == 0.0)
                            or (y0 == 0.0 and y1 == 1.0)
                        )
                    except Exception:
                        at_bottom = True

                    # Insert the message frame into the text widget and keep a
                    # reference so we can update wraplengths on resize.
                    try:
                        self._text_widget.window_create(tk.END, window=msg_frame)
                        # Add a newline after the frame to ensure separation
                        self._text_widget.insert(tk.END, "\n")
                        self._message_frames.append({"frame": msg_frame, "body": body_label, "indent": indent_px})
                    except Exception:
                        # Fallback: insert plain text if window_create fails
                        self._text_widget.insert(tk.END, prefix + "\n")
                        self._text_widget.insert(tk.END, display_text + "\n\n")

                    # Auto-scroll only when the view was at the bottom before insertion
                    if at_bottom:
                        try:
                            # Ensure geometry is updated before forcing view move.
                            try:
                                self._text_widget.update_idletasks()
                            except Exception:
                                pass
                            # Prefer moving the vertical view directly to the end.
                            try:
                                self._text_widget.yview_moveto(1.0)
                            except Exception:
                                try:
                                    self._text_widget.see(tk.END)
                                except Exception:
                                    pass
                            logger.debug("Headless UI autoscroll: moved to bottom (y0=%r,y1=%r)", y0, y1)
                        except Exception:
                            pass
                finally:
                    try:
                        self._text_widget.config(state="disabled")
                    except Exception:
                        pass

            def _drain_queue(self):
                if self._root is None:
                    return
                while True:
                    try:
                        kind, payload = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if kind == "__close__":
                        self._on_close()
                        return
                    if kind == "entry":
                        self._append_entry(payload)
                self._root.after(100, self._drain_queue)

            def _submit_current_text(self):
                if self._entry_var is None:
                    return
                text = self._entry_var.get().strip()
                if not text:
                    return
                self._entry_var.set("")
                self._command_callback(text)

            def _on_submit(self, _event):
                self._submit_current_text()
                return "break"

            def _on_close(self):
                if self._closed.is_set():
                    return
                self._closed.set()
                if self._root is not None:
                    try:
                        self._root.destroy()
                    except Exception:
                        pass
                


class LocalChatMessage:
    """Telegram-like message shim used by the headless command bridge."""

    def __init__(self, bot, chat_id, text):
        self.bot = bot
        self.chat_id = chat_id
        self.text = text

    async def reply_text(self, text, parse_mode=None, reply_markup=None, **kwargs):
        return await self.bot.send_message(
            chat_id=self.chat_id,
            text=text,
            parse_mode=parse_mode,
            reply_markup=reply_markup,
            **kwargs,
        )


class LocalChatUpdate:
    """Minimal Telegram Update-compatible shim for command handlers."""

    def __init__(self, bot, user_id, text):
        self.effective_user = SimpleNamespace(id=user_id)
        self.message = LocalChatMessage(bot, user_id, text)


class HeadlessBot:
    """Async bot facade used by the trading engine in local headless mode."""

    def __init__(self, transcript_store, chat_window=None):
        self._transcript_store = transcript_store
        self._chat_window = chat_window
        self.sent_messages = []

    async def send_message(self, chat_id, text, parse_mode=None, reply_markup=None, **kwargs):
        del chat_id, reply_markup, kwargs
        entry = self._transcript_store.append("BOT", text, parse_mode=parse_mode)
        self.sent_messages.append(entry)
        if self._chat_window is not None:
            self._chat_window.post_entry(entry)
        try:
            logger.debug("[HEADLESS CHAT] %s", entry.display_text.replace("\n", " | ")[:800])
        except Exception:
            logger.debug("[HEADLESS CHAT] bot message recorded")
        return entry


class HeadlessApp:
    """Application-like object that mirrors Telegram bot behavior locally."""

    def __init__(self, admin_user_id, base_dir, command_handlers, window_factory=None):
        self.admin_user_id = int(admin_user_id)
        self._command_handlers = {
            str(name).lstrip("/").lower(): handler
            for name, handler in dict(command_handlers or {}).items()
        }
        self._transcript_store = ChatTranscriptStore(base_dir)
        self._chat_window = (window_factory or ThreadedHeadlessChatWindow)(self.submit_user_message)
        self.bot = HeadlessBot(self._transcript_store, chat_window=self._chat_window)
        self.loop = None

    def add_handler(self, *args, **kwargs):
        del args, kwargs
        return None

    def attach_loop(self, loop):
        self.loop = loop

    def start(self):
        try:
            return self._chat_window.start()
        except Exception as exc:
            logger.exception("Headless chat UI failed to start: %s", exc)
            return False

    def stop(self):
        try:
            self._chat_window.stop()
        except Exception:
            pass

    def submit_user_message(self, text):
        clean_text = str(text or "").strip()
        if not clean_text:
            return None
        self._record_local_entry("YOU", clean_text)
        if self.loop is None:
            self._record_local_entry(
                "SYSTEM",
                "Bot startup is still in progress. Wait a moment and send the command again.",
            )
            return None
        future = asyncio.run_coroutine_threadsafe(
            self._dispatch_user_message(clean_text),
            self.loop,
        )
        return future

    def _record_local_entry(self, sender, text, parse_mode=None):
        entry = self._transcript_store.append(sender, text, parse_mode=parse_mode)
        if self._chat_window is not None:
            self._chat_window.post_entry(entry)
        return entry

    async def _dispatch_user_message(self, text):
        if not text.startswith("/"):
            await self.bot.send_message(
                chat_id=self.admin_user_id,
                text="Headless chat accepts Telegram-style commands only. Try /help.",
            )
            return

        parts = text.split()
        command_name = parts[0].split("@", 1)[0].lstrip("/").lower()
        handler = self._command_handlers.get(command_name)
        if handler is None:
            await self.bot.send_message(
                chat_id=self.admin_user_id,
                text=f"Unknown command: {parts[0]}\nUse /help to list the supported commands.",
            )
            return

        update = LocalChatUpdate(self.bot, self.admin_user_id, text)
        context = SimpleNamespace(args=parts[1:])
        try:
            await handler(update, context)
        except Exception as exc:
            logger.exception("Headless command bridge failed for %s", text)
            await self.bot.send_message(
                chat_id=self.admin_user_id,
                text=f"⚠️ Headless command failed: {exc}",
            )