/*! app.js - served minified automatically (see app/core/minify.py) */
// No inline scripts anywhere: the strict CSP only runs scripts that carry the request nonce.
//
// base.html loads this file on every page (with defer, so it runs once the HTML is parsed).
// It does three things:
//   1. CSRF: adds the CSRF token header to same-origin fetch() calls that change data.
//   2. Niceties: flash messages fade out, forms with data-confirm="..." ask before they are
//      sent, and submit buttons are disabled after the first click (no double submits).
//   3. The streaming AI chat, only on the page that has #chat-form (chat.html).
// All behavior is attached here with addEventListener and data-* attributes, because the CSP
// also blocks inline handlers (onclick="...") and javascript: URLs in the HTML.

// Everything runs inside this function so that no variable leaks into the global scope.
(() => {
  "use strict";

  // ------------------------------------------------------------------ CSRF
  // The token is rendered into <meta name="csrf-token"> by base.html. Every same-origin
  // unsafe fetch() automatically carries it in the configured header.
  // HTML forms do not need this: they send the token in the hidden field from csrf_input().
  const meta = (name) => document.querySelector(`meta[name="${name}"]`)?.getAttribute("content") ?? "";
  const csrfToken = meta("csrf-token");
  const csrfHeader = meta("csrf-header") || "X-CSRF-Token";
  // Methods that never change data: the server does not CSRF-check them (app/core/csrf.py).
  const SAFE = new Set(["GET", "HEAD", "OPTIONS", "TRACE"]);
  const nativeFetch = window.fetch.bind(window);

  // window.fetch is replaced for every script on the page, so your own fetch() calls get the
  // header too. Accepts both fetch(url, options) and fetch(new Request(...)).
  window.fetch = (input, init = {}) => {
    const method = (init.method || (input instanceof Request ? input.method : "GET")).toUpperCase();
    const url = new URL(input instanceof Request ? input.url : String(input), window.location.href);
    // Only requests that change data, and only to this site: the token must never be sent
    // to another origin.
    if (!SAFE.has(method) && url.origin === window.location.origin && csrfToken) {
      // Start from the caller's headers (or those of the Request object) so none get lost,
      // and keep a token header the caller already set.
      const headers = new Headers(init.headers || (input instanceof Request ? input.headers : undefined));
      if (!headers.has(csrfHeader)) headers.set(csrfHeader, csrfToken);
      // The session cookie must go along: the token is checked against the session.
      init = { ...init, headers, credentials: init.credentials ?? "same-origin" };
    }
    return nativeFetch(input, init);
  };

  // ------------------------------------------------------------ niceties
  // Flash messages (role="status", rendered by base.html) disappear after 6 s: "is-hiding"
  // starts the 0.4 s fade in app.css, then the element is removed. Error boxes
  // (role="alert", macros/forms.html) stay visible.
  document.querySelectorAll(".flash[role=status]").forEach((el) => {
    setTimeout(() => {
      el.classList.add("is-hiding");
      setTimeout(() => el.remove(), 450);
    }, 6000);
  });

  // One listener on the document sees the submit of every form (the event bubbles up).
  // A form with data-confirm="Question?" asks first and is not sent on "Cancel" (the Delete
  // buttons in uploads.html; an inline onclick="return confirm()" would be blocked by the CSP).
  // Then its submit buttons are disabled so a double click cannot send it twice. The chat
  // form is skipped: it stays on the page and re-enables its own button.
  document.addEventListener("submit", (event) => {
    const form = event.target;
    if (!(form instanceof HTMLFormElement)) return;
    const question = form.dataset.confirm;
    if (question && !window.confirm(question)) {
      event.preventDefault();
      return;
    }
    if (form.id !== "chat-form") {
      form.querySelectorAll("button[type=submit]").forEach((b) => { b.disabled = true; });
    }
  });

  // The browser's Back button can restore a page from its back/forward cache exactly as it
  // was left - with the buttons disabled above. Enable them again in that case.
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) {
      document.querySelectorAll("form button[type=submit][disabled]").forEach((b) => { b.disabled = false; });
    }
  });

  // ------------------------------------------------------- streaming chat
  // Only on the chat page (chat.html, element ids chat-form / chat-log / chat-input). The
  // server side is POST /ai/chat/stream in app/routers/ai.py.
  const chatForm = document.getElementById("chat-form");
  if (chatForm) {
    const log = document.getElementById("chat-log");
    const input = document.getElementById("chat-input");
    const button = chatForm.querySelector("button[type=submit]");
    // The conversation so far, as {role, content} objects. The last 10 entries go with every
    // new message so the model has context; the server limits them again (app/schemas/chat.py).
    const history = [];

    // Adds a chat bubble (role "user" or "assistant": CSS class msg-<role>) and scrolls to it.
    const bubble = (role, text = "") => {
      const div = document.createElement("div");
      div.className = `msg msg-${role}`;
      div.textContent = text; // textContent: model output is never parsed as HTML
      log.appendChild(div);
      log.scrollTop = log.scrollHeight;
      return div;
    };

    // Parse a text/event-stream body: events separated by a blank line, "data:" lines.
    // Why not the browser's EventSource? It can only make GET requests without a body or
    // custom headers, but the chat needs a POST with JSON and the CSRF header. So the body
    // of a normal fetch() is read piece by piece. A piece can end in the middle of an event,
    // so text is buffered until the blank line that ends each event.
    async function* sseEvents(response) {
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        // stream: true keeps a character whose bytes are split across two pieces intact.
        buffer += decoder.decode(value, { stream: true });
        let boundary;
        while ((boundary = buffer.indexOf("\n\n")) !== -1) {
          const raw = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          let event = "message";
          const data = [];
          for (const line of raw.split("\n")) {
            if (line.startsWith("event:")) event = line.slice(6).trim();
            else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
          }
          yield { event, data: data.join("\n") };
        }
      }
    }

    // What the server streams back (sse() in app/services/llm.py):
    //   data: {"delta": "..."}                  the next piece of the reply, many times
    //   event: done                             the reply is complete
    //   event: error, data: {"detail": "..."}   the model failed in the middle of the reply
    // Problems found before streaming starts (invalid input, 429 rate limit, gateway down)
    // arrive as an ordinary HTTP error with a JSON {"detail": ...} body instead.
    chatForm.addEventListener("submit", async (event) => {
      // Stay on the page: the message is sent with fetch() below, not by the browser.
      event.preventDefault();
      const text = input.value.trim();
      if (!text) return;
      input.value = "";
      button.disabled = true;
      bubble("user", text);
      const answer = bubble("assistant", "…");
      let received = "";
      try {
        // fetch() is the CSRF-adding wrapper from the top of this file.
        const response = await fetch(chatForm.dataset.endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
          body: JSON.stringify({ message: text, history: history.slice(-10) }),
        });
        if (!response.ok) {
          const body = await response.json().catch(() => ({}));
          // FastAPI validation errors are a list of {loc, msg, ...}; others a string.
          const detail = Array.isArray(body.detail)
            ? body.detail.map((item) => item.msg || JSON.stringify(item)).join("; ")
            : body.detail;
          throw new Error(detail || `HTTP ${response.status}`);
        }
        for await (const { event: kind, data } of sseEvents(response)) {
          if (kind === "error") throw new Error(JSON.parse(data).detail ?? "stream error");
          if (kind === "done") break;
          received += JSON.parse(data).delta ?? "";
          answer.textContent = received;
          log.scrollTop = log.scrollHeight;
        }
        // Remembered only when no error was thrown, so a failed turn is not sent as context.
        history.push({ role: "user", content: text }, { role: "assistant", content: received });
      } catch (err) {
        answer.className = "msg msg-error";
        answer.textContent = `Error: ${err.message}`;
      } finally {
        button.disabled = false;
        input.focus();
      }
    });
  }
})();
