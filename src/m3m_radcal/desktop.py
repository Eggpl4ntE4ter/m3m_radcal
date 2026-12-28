"""Show the GUI in its own window on Windows, using pywebview and Edge WebView2."""

from __future__ import annotations

import logging
import platform
import threading
from collections.abc import Callable

log = logging.getLogger(__name__)

# A window that shows nothing for this long is given up on.
_LOAD_TIMEOUT_S = 45.0


def _has_webview2() -> bool:
    """Return whether pywebview will use Edge WebView2.

    Without it pywebview falls back to Internet Explorer's engine, which cannot
    show the GUI.
    """
    from webview.platforms import winforms

    return bool(winforms.is_chromium)


def show_window(
    title: str,
    url: str,
    quit_event: threading.Event,
    may_close: Callable[[Callable[[str], bool]], bool],
) -> bool:
    """Show url in a window until it is closed.

    Must be called on the main thread.  The window also closes when quit_event is
    set.  may_close is called when the user closes the window, with a function
    that asks an OK/Cancel question; returning False keeps the window open.

    Returns False if the window could not be shown, so the caller can use the
    browser instead.
    """
    if platform.system() != "Windows":
        return False
    failed = threading.Event()
    try:
        import webview

        if not _has_webview2():
            log.warning("Edge WebView2 is not installed; using the browser")
            return False
        window = webview.create_window(
            title, url, width=1040, height=900, min_size=(700, 500), text_select=True
        )

        if window is None:
            return False

        def on_closing() -> bool:
            if quit_event.is_set() or failed.is_set():
                return True

            def ask(text: str) -> bool:
                return bool(window.create_confirmation_dialog(title, text))

            return may_close(ask)

        def close_on_quit() -> None:
            quit_event.wait()
            if not window.events.closed.is_set():
                window.destroy()

        def give_up_if_blank() -> None:
            if window.events.loaded.wait(_LOAD_TIMEOUT_S):
                return
            if not window.events.closed.is_set():
                failed.set()
                window.destroy()

        window.events.closing += on_closing
        for watch in (close_on_quit, give_up_if_blank):
            threading.Thread(target=watch, daemon=True).start()
        webview.start()
    except Exception:
        log.warning("The app window could not be opened", exc_info=True)
        return False
    return not failed.is_set()
