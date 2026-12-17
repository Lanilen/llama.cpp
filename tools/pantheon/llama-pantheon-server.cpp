#include "arg.h"
#include "common.h"
#include "llama-pantheon.h"
#include "llama.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace {

std::atomic<bool> g_stop_requested{false};
httplib::Server * g_srv_ptr = nullptr;

void handle_signal(int) {
    g_stop_requested.store(true);
    if (g_srv_ptr) {
        g_srv_ptr->stop();
    }
}

llama_pantheon_effort parse_effort(const std::string & s) {
    if (s == "off" || s == "none" || s == "0") return LLAMA_PANTHEON_EFFORT_OFF;
    if (s == "low")                            return LLAMA_PANTHEON_EFFORT_LOW;
    if (s == "high")                           return LLAMA_PANTHEON_EFFORT_HIGH;
    return LLAMA_PANTHEON_EFFORT_MEDIUM;
}

const char * effort_name(llama_pantheon_effort e) {
    switch (e) {
        case LLAMA_PANTHEON_EFFORT_OFF:    return "off";
        case LLAMA_PANTHEON_EFFORT_LOW:    return "low";
        case LLAMA_PANTHEON_EFFORT_MEDIUM: return "medium";
        case LLAMA_PANTHEON_EFFORT_HIGH:   return "high";
    }
    return "medium";
}

llama_pantheon_rw_temp_mode parse_rw_temp_mode(const std::string & s) {
    if (s == "window")   return LLAMA_PANTHEON_RW_TEMP_WINDOW;
    if (s == "step")     return LLAMA_PANTHEON_RW_TEMP_STEP;
    if (s == "burst")    return LLAMA_PANTHEON_RW_TEMP_BURST;
    if (s == "pantheon") return LLAMA_PANTHEON_RW_TEMP_PANTHEON;
    return LLAMA_PANTHEON_RW_TEMP_OFF;
}

const char * rw_temp_mode_name(llama_pantheon_rw_temp_mode m) {
    switch (m) {
        case LLAMA_PANTHEON_RW_TEMP_OFF:      return "off";
        case LLAMA_PANTHEON_RW_TEMP_WINDOW:   return "window";
        case LLAMA_PANTHEON_RW_TEMP_STEP:     return "step";
        case LLAMA_PANTHEON_RW_TEMP_BURST:    return "burst";
        case LLAMA_PANTHEON_RW_TEMP_PANTHEON: return "pantheon";
    }
    return "off";
}

std::vector<llama_token> tokenize_prompt(const llama_vocab * vocab, const std::string & text) {
    int32_t cap = (int32_t) text.size() + 32;
    std::vector<llama_token> toks((size_t) cap);
    int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), cap, false, true);
    if (n < 0) {
        toks.resize((size_t) (-n));
        n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), -n, false, true);
    }
    if (n < 0) {
        return {};
    }
    toks.resize((size_t) n);
    return toks;
}

std::string strip_think_block(const std::string & s) {
    const size_t pos = s.rfind("</think>");
    if (pos == std::string::npos) {
        return s;
    }
    std::string out = s.substr(pos + 8);
    size_t i = 0;
    while (i < out.size() && (out[i] == '\n' || out[i] == '\r' || out[i] == ' ' || out[i] == '\t')) {
        ++i;
    }
    return out.substr(i);
}

std::string trim_ws(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

std::string extract_msg_text(const json & content) {
    if (content.is_string()) {
        return content.get<std::string>();
    }
    if (content.is_array()) {
        std::string out;
        for (const auto & part : content) {
            if (part.is_object() && part.value("type", "") == "text" && part.contains("text")) {
                out += part["text"].get<std::string>();
            }
        }
        return out;
    }
    return "";
}

// Render ChatML prompt (Qwen3.5 thinking convention: strip prior <think> blocks from history).
std::string build_chatml_prompt(const json & messages, bool thinking) {
    std::string out;
    for (const auto & m : messages) {
        if (!m.is_object()) continue;
        const std::string role = m.value("role", "user");
        std::string content = m.contains("content") ? extract_msg_text(m["content"]) : "";
        if (role == "assistant") {
            content = strip_think_block(content);
        }
        out += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
    }
    if (thinking) {
        out += "<|im_start|>assistant\n<think>\n";
    } else {
        out += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    return out;
}

void split_think_and_answer(const std::string & raw, bool thinking, std::string & out_think, std::string & out_answer) {
    std::string clean = raw;
    const std::string im_end = "<|im_end|>";
    size_t p = clean.find(im_end);
    if (p != std::string::npos) {
        clean.erase(p);
    }
    if (!thinking) {
        out_think.clear();
        out_answer = trim_ws(clean);
        return;
    }
    const size_t close_pos = clean.find("</think>");
    if (close_pos == std::string::npos) {
        out_think  = trim_ws(clean);
        out_answer.clear();
    } else {
        out_think  = trim_ws(clean.substr(0, close_pos));
        out_answer = trim_ws(clean.substr(close_pos + 8));
    }
}

std::string basename_no_ext(const std::string & path) {
    size_t slash = path.find_last_of("/\\");
    std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    const std::string ext = ".gguf";
    if (base.size() > ext.size() && base.compare(base.size() - ext.size(), ext.size(), ext) == 0) {
        base.erase(base.size() - ext.size());
    }
    return base.empty() ? "bicameral" : base;
}

static const char * kIndexHtml = R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bicameral — Looper + Pantheon + Thanatos</title>
<style>
  :root { --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --think:#1c2128; --pill:#21262d; --green:#3fb950; --amber:#d29922; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; display:flex; flex-direction:column; height:100vh; }
  header { padding:12px 18px; background:var(--panel); border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; }
  header h1 { margin:0; font-size:16px; font-weight:600; display:flex; align-items:center; gap:8px; }
  .badge { font-size:11px; padding:2px 8px; border-radius:999px; background:var(--pill); border:1px solid var(--border); color:var(--muted); }
  .badge.on { color:var(--green); border-color:#238636; }
  .controls { display:flex; flex-wrap:wrap; align-items:center; gap:10px; font-size:12px; color:var(--muted); }
  .controls select, .controls input[type=number] { background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:4px 8px; font-size:12px; }
  .controls label { display:flex; align-items:center; gap:4px; cursor:pointer; }
  .controls button { background:var(--pill); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:4px 10px; cursor:pointer; font-size:12px; }
  .controls button:hover { border-color:var(--accent); }
  main { flex:1; overflow-y:auto; padding:18px; max-width:920px; width:100%; margin:0 auto; display:flex; flex-direction:column; gap:14px; }
  .msg { padding:12px 16px; border-radius:10px; line-height:1.55; white-space:pre-wrap; word-break:break-word; }
  .msg.user { background:#1f3a5f; align-self:flex-end; max-width:82%; }
  .msg.assistant { background:var(--panel); border:1px solid var(--border); align-self:stretch; }
  details.think { background:var(--think); border:1px solid var(--border); border-radius:8px; padding:8px 12px; margin-bottom:10px; }
  details.think summary { cursor:pointer; font-size:12px; color:var(--muted); user-select:none; }
  details.think pre { margin:8px 0 0; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; color:#b1bac4; white-space:pre-wrap; word-break:break-word; max-height:360px; overflow-y:auto; }
  .answer { font-size:14px; }
  .telemetry { margin-top:10px; display:flex; flex-wrap:wrap; gap:6px; }
  .pill { font-size:11px; padding:2px 8px; border-radius:999px; background:var(--pill); border:1px solid var(--border); color:var(--muted); font-family:ui-monospace,monospace; }
  .pill.warn { color:var(--amber); border-color:#9e6a03; }
  .pill.good { color:var(--green); border-color:#238636; }
  footer { padding:12px 18px; background:var(--panel); border-top:1px solid var(--border); }
  form { max-width:920px; margin:0 auto; display:flex; gap:10px; }
  textarea { flex:1; resize:none; background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:10px 12px; font-family:inherit; font-size:14px; min-height:46px; max-height:180px; }
  textarea:focus { outline:none; border-color:var(--accent); }
  button.send { background:#238636; color:#fff; border:none; border-radius:8px; padding:0 18px; font-weight:600; cursor:pointer; }
  button.send:disabled { opacity:0.5; cursor:not-allowed; }
</style>
</head>
<body>
<header>
  <h1>
    <span id="modelName">Bicameral</span>
    <span id="bLoop" class="badge">Looper</span>
    <span id="bPan" class="badge">Pantheon</span>
    <span id="bTha" class="badge">Thanatos</span>
  </h1>
  <div class="controls">
    <label>Effort:
      <select id="effort">
        <option value="medium" selected>medium</option>
        <option value="low">low</option>
        <option value="high">high</option>
        <option value="off">off</option>
      </select>
    </label>
    <label><input type="checkbox" id="thinking" checked> Think</label>
    <label><input type="checkbox" id="thanatos" checked> Thanatos</label>
    <label>Max tok: <input type="number" id="maxTok" value="4096" min="64" max="65536" step="256" style="width:76px"></label>
    <button type="button" id="clearBtn">Clear</button>
  </div>
</header>
<main id="chat"></main>
<footer>
  <form id="form">
    <textarea id="input" rows="2" placeholder="Ask a math, logic, or coding question... (Enter to send, Shift+Enter for newline)"></textarea>
    <button class="send" id="sendBtn" type="submit">Send</button>
  </form>
</footer>
<script>
const chat = document.getElementById('chat');
const input = document.getElementById('input');
const sendBtn = document.getElementById('sendBtn');
let history = [];
let busy = false;

fetch('/health').then(r => r.json()).then(h => {
  document.getElementById('modelName').textContent = h.model || 'Bicameral';
  if (h.loop) document.getElementById('bLoop').classList.add('on');
  if (h.pantheon) document.getElementById('bPan').classList.add('on');
  if (h.thanatos) document.getElementById('bTha').classList.add('on');
  document.getElementById('thanatos').checked = !!h.thanatos;
  if (h.effort) document.getElementById('effort').value = h.effort;
}).catch(() => {});

document.getElementById('clearBtn').onclick = () => { if (!busy) { history = []; chat.innerHTML = ''; } };
input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); document.getElementById('form').requestSubmit(); }
});

function addPill(container, text, cls='') {
  const s = document.createElement('span');
  s.className = 'pill ' + cls;
  s.textContent = text;
  container.appendChild(s);
}

document.getElementById('form').onsubmit = async (e) => {
  e.preventDefault();
  const prompt = input.value.trim();
  if (!prompt || busy) return;
  busy = true; sendBtn.disabled = true; input.value = '';
  history.push({ role: 'user', content: prompt });

  const uDiv = document.createElement('div');
  uDiv.className = 'msg user';
  uDiv.textContent = prompt;
  chat.appendChild(uDiv);

  const aDiv = document.createElement('div');
  aDiv.className = 'msg assistant';
  const details = document.createElement('details');
  details.className = 'think';
  details.open = true;
  const summary = document.createElement('summary');
  summary.textContent = 'Thinking...';
  const thinkPre = document.createElement('pre');
  details.appendChild(summary);
  details.appendChild(thinkPre);
  const ansDiv = document.createElement('div');
  ansDiv.className = 'answer';
  const telDiv = document.createElement('div');
  telDiv.className = 'telemetry';
  if (document.getElementById('thinking').checked) aDiv.appendChild(details);
  aDiv.appendChild(ansDiv);
  aDiv.appendChild(telDiv);
  chat.appendChild(aDiv);
  chat.scrollTop = chat.scrollHeight;

  let fullAns = '';
  try {
    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: document.getElementById('modelName').textContent,
        messages: history,
        stream: true,
        thinking: document.getElementById('thinking').checked,
        reasoning_effort: document.getElementById('effort').value,
        thanatos: document.getElementById('thanatos').checked,
        max_tokens: parseInt(document.getElementById('maxTok').value, 10) || 4096
      })
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const ln of lines) {
        if (!ln.startsWith('data: ')) continue;
        const payload = ln.slice(6).trim();
        if (payload === '[DONE]') continue;
        try {
          const j = JSON.parse(payload);
          const ch = j.choices && j.choices[0];
          if (ch && ch.delta) {
            if (ch.delta.reasoning_content) {
              thinkPre.textContent += ch.delta.reasoning_content;
              thinkPre.scrollTop = thinkPre.scrollHeight;
            }
            if (ch.delta.content) {
              fullAns += ch.delta.content;
              ansDiv.textContent = fullAns;
              if (details.open) { summary.textContent = 'Reasoning trace'; details.open = false; }
            }
          }
          if (j.x_bicameral) {
            const b = j.x_bicameral;
            summary.textContent = `Reasoning trace (${b.n_tokens || 0} tok)`;
            telDiv.innerHTML = '';
            if (b.top_domain) addPill(telDiv, `god: ${b.top_domain}`);
            if (b.n_rewinds > 0) addPill(telDiv, `rewinds: ${b.n_rewinds}`, 'warn');
            if (b.closed_by_delphi) addPill(telDiv, 'Delphi closed', 'good');
            if (b.doom_escapes > 0 || b.closed_by_doomloop) addPill(telDiv, `Thanatos: ${b.doom_escapes}${b.closed_by_doomloop ? ' (closed)' : ''}`, 'warn');
            if (b.avg_passes) addPill(telDiv, `avg passes: ${b.avg_passes.toFixed(2)}`);
            if (b.tok_per_s) addPill(telDiv, `${b.tok_per_s.toFixed(1)} fwd/s`);
          }
        } catch (_) {}
      }
      chat.scrollTop = chat.scrollHeight;
    }
    history.push({ role: 'assistant', content: fullAns });
  } catch (err) {
    ansDiv.textContent = 'Error: ' + err.message;
  } finally {
    busy = false; sendBtn.disabled = false; input.focus();
  }
};
</script>
</body>
</html>)HTML";

} // namespace

int main(int argc, char ** argv) {
    std::string host            = "0.0.0.0";
    int         port            = 8080;
    std::string alias;
    std::string api_key;
    int32_t     default_max_new = 4096;

    std::string rw_temp_mode_str     = "off";
    float       rw_temp_val          = 0.4f;
    int32_t     rw_temp_window       = 1024;
    int32_t     rw_temp_min_rw       = 3;
    float       rw_temp_burst_fr     = 0.25f;
    float       rw_temp_cooloff_mult = 0.0f;
    int32_t     rw_temp_step_offset  = 0;
    float       norw_think_temp      = -1.0f;
    bool        rw_temp_cool_think   = false;
    bool        code_struct_boundaries = false;
    bool        code_splice            = false;
    bool        code_splice_only       = false;
    bool        code_strict_guard      = false;
    int32_t     code_max_rewinds       = -1;
    float       code_rewind_alpha      = -1.0f;
    float       pantheon_pre_thr       = -1.0f;
    float       pantheon_onset_thr     = -1.0f;
    bool        doom_catch             = false;
    int32_t     doom_kmer_len          = 16;
    int32_t     doom_window            = 4096;
    int32_t     doom_kmer_repeats      = 12;
    int32_t     doom_min_span          = 48;
    float       doom_sat_ratio         = 0.30f;
    int32_t     doom_max_escapes       = 3;
    float       doom_temp              = 0.8f;
    int32_t     doom_temp_tokens       = 100;
    int32_t     doom_min_think_after   = 48;
    int32_t     doom_rollback_step     = 0;
    std::vector<std::string> thanatos_phrases;
    std::vector<std::string> thanatos_phrase_slots(3);

    bool cli_set_pantheon_effort      = (std::getenv("LLAMA_ARG_PANTHEON_EFFORT") != nullptr);
    bool cli_set_rw_temp_mode         = false;
    bool cli_set_rw_temp_val          = false;
    bool cli_set_rw_temp_window       = false;
    bool cli_set_rw_temp_min_rw       = false;
    bool cli_set_rw_temp_burst_fr     = false;
    bool cli_set_rw_temp_cooloff_mult = false;
    bool cli_set_rw_temp_step_offset  = false;
    bool cli_set_norw_think_temp      = false;
    bool cli_set_rw_temp_cool_think   = false;
    bool cli_set_code_struct          = false;
    bool cli_set_code_splice          = false;
    bool cli_set_code_splice_only     = false;
    bool cli_set_code_strict_guard    = false;
    bool cli_set_code_max_rewinds     = false;
    bool cli_set_code_rewind_alpha    = false;
    bool cli_set_doom_catch           = false;
    bool cli_set_doom_kmer_len        = false;
    bool cli_set_doom_window          = false;
    bool cli_set_doom_kmer_repeats    = false;
    bool cli_set_doom_min_span        = false;
    bool cli_set_doom_sat_ratio       = false;
    bool cli_set_doom_max_escapes     = false;
    bool cli_set_doom_temp            = false;
    bool cli_set_doom_temp_tokens     = false;
    bool cli_set_doom_min_think_after = false;
    bool cli_set_doom_rollback_step   = false;

    std::vector<char *> fwd_argv;
    fwd_argv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::fprintf(stderr,
                "Usage: %s -m MODEL.gguf [--loop-adapter LOOP.gguf] [--pantheon SIDECAR.gguf]\n"
                "          [--host 0.0.0.0] [--port 8080] [--alias NAME] [--api-key KEY] [llama args...]\n\n"
                "OpenAI-compatible HTTP server (/v1/chat/completions, /v1/models, /health) + embedded chat UI (GET /)\n"
                "running the full Looper + Pantheon + Delphi + Thanatos stack.\n"
                "Reads baked loop.default.* and pantheon.default.* GGUF metadata automatically; CLI flags override.\n",
                argv[0]);
            return 0;
        } else if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if ((std::strcmp(argv[i], "--alias") == 0 || std::strcmp(argv[i], "-a") == 0) && i + 1 < argc) {
            alias = argv[++i];
        } else if (std::strcmp(argv[i], "--api-key") == 0 && i + 1 < argc) {
            api_key = argv[++i];
        } else if (std::strcmp(argv[i], "--max-new") == 0 && i + 1 < argc) {
            default_max_new = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--rw-temp-mode") == 0 && i + 1 < argc) {
            rw_temp_mode_str = argv[++i]; cli_set_rw_temp_mode = true;
        } else if (std::strcmp(argv[i], "--rw-temp-val") == 0 && i + 1 < argc) {
            rw_temp_val = (float) std::atof(argv[++i]); cli_set_rw_temp_val = true;
        } else if (std::strcmp(argv[i], "--rw-temp-window") == 0 && i + 1 < argc) {
            rw_temp_window = std::atoi(argv[++i]); cli_set_rw_temp_window = true;
        } else if (std::strcmp(argv[i], "--rw-temp-min-rw") == 0 && i + 1 < argc) {
            rw_temp_min_rw = std::atoi(argv[++i]); cli_set_rw_temp_min_rw = true;
        } else if (std::strcmp(argv[i], "--rw-temp-burst-frac") == 0 && i + 1 < argc) {
            rw_temp_burst_fr = (float) std::atof(argv[++i]); cli_set_rw_temp_burst_fr = true;
        } else if (std::strcmp(argv[i], "--rw-temp-cooloff-mult") == 0 && i + 1 < argc) {
            rw_temp_cooloff_mult = (float) std::atof(argv[++i]); cli_set_rw_temp_cooloff_mult = true;
        } else if (std::strcmp(argv[i], "--rw-temp-step-offset") == 0 && i + 1 < argc) {
            rw_temp_step_offset = std::atoi(argv[++i]); cli_set_rw_temp_step_offset = true;
        } else if (std::strcmp(argv[i], "--norw-think-temp") == 0 && i + 1 < argc) {
            norw_think_temp = (float) std::atof(argv[++i]); cli_set_norw_think_temp = true;
        } else if (std::strcmp(argv[i], "--rw-temp-cool-after-think") == 0) {
            rw_temp_cool_think = true; cli_set_rw_temp_cool_think = true;
        } else if (std::strcmp(argv[i], "--no-rw-temp-cool-after-think") == 0) {
            rw_temp_cool_think = false; cli_set_rw_temp_cool_think = true;
        } else if (std::strcmp(argv[i], "--code-struct-boundaries") == 0) {
            code_struct_boundaries = true; cli_set_code_struct = true;
        } else if (std::strcmp(argv[i], "--no-code-struct-boundaries") == 0) {
            code_struct_boundaries = false; cli_set_code_struct = true;
        } else if (std::strcmp(argv[i], "--code-splice") == 0) {
            code_splice = true; cli_set_code_splice = true;
        } else if (std::strcmp(argv[i], "--no-code-splice") == 0) {
            code_splice = false; cli_set_code_splice = true;
        } else if (std::strcmp(argv[i], "--code-splice-only") == 0) {
            code_splice_only = true; cli_set_code_splice_only = true;
        } else if (std::strcmp(argv[i], "--no-code-splice-only") == 0) {
            code_splice_only = false; cli_set_code_splice_only = true;
        } else if (std::strcmp(argv[i], "--code-strict-guard") == 0) {
            code_strict_guard = true; cli_set_code_strict_guard = true;
        } else if (std::strcmp(argv[i], "--no-code-strict-guard") == 0) {
            code_strict_guard = false; cli_set_code_strict_guard = true;
        } else if (std::strcmp(argv[i], "--code-max-rewinds") == 0 && i + 1 < argc) {
            code_max_rewinds = std::atoi(argv[++i]); cli_set_code_max_rewinds = true;
        } else if (std::strcmp(argv[i], "--code-rewind-alpha") == 0 && i + 1 < argc) {
            code_rewind_alpha = (float) std::atof(argv[++i]); cli_set_code_rewind_alpha = true;
        } else if (std::strcmp(argv[i], "--pantheon-pre-thr") == 0 && i + 1 < argc) {
            pantheon_pre_thr = (float) std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--pantheon-onset-thr") == 0 && i + 1 < argc) {
            pantheon_onset_thr = (float) std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--thanatos") == 0 || std::strcmp(argv[i], "--doom-catch") == 0) {
            doom_catch = true; cli_set_doom_catch = true;
        } else if (std::strcmp(argv[i], "--no-thanatos") == 0 || std::strcmp(argv[i], "--no-doom-catch") == 0) {
            doom_catch = false; cli_set_doom_catch = true;
        } else if ((std::strcmp(argv[i], "--thanatos-kmer") == 0 || std::strcmp(argv[i], "--doom-kmer") == 0) && i + 1 < argc) {
            doom_kmer_len = std::atoi(argv[++i]); cli_set_doom_kmer_len = true;
        } else if ((std::strcmp(argv[i], "--thanatos-window") == 0 || std::strcmp(argv[i], "--doom-window") == 0) && i + 1 < argc) {
            doom_window = std::atoi(argv[++i]); cli_set_doom_window = true;
        } else if ((std::strcmp(argv[i], "--thanatos-kmer-repeats") == 0 || std::strcmp(argv[i], "--doom-kmer-repeats") == 0) && i + 1 < argc) {
            doom_kmer_repeats = std::atoi(argv[++i]); cli_set_doom_kmer_repeats = true;
        } else if ((std::strcmp(argv[i], "--thanatos-min-span") == 0 || std::strcmp(argv[i], "--doom-min-span") == 0) && i + 1 < argc) {
            doom_min_span = std::atoi(argv[++i]); cli_set_doom_min_span = true;
        } else if ((std::strcmp(argv[i], "--thanatos-sat-ratio") == 0 || std::strcmp(argv[i], "--doom-sat-ratio") == 0) && i + 1 < argc) {
            doom_sat_ratio = (float) std::atof(argv[++i]); cli_set_doom_sat_ratio = true;
        } else if ((std::strcmp(argv[i], "--thanatos-max-escapes") == 0 || std::strcmp(argv[i], "--doom-max-escapes") == 0) && i + 1 < argc) {
            doom_max_escapes = std::atoi(argv[++i]); cli_set_doom_max_escapes = true;
        } else if ((std::strcmp(argv[i], "--thanatos-temp") == 0 || std::strcmp(argv[i], "--doom-temp") == 0) && i + 1 < argc) {
            doom_temp = (float) std::atof(argv[++i]); cli_set_doom_temp = true;
        } else if ((std::strcmp(argv[i], "--thanatos-temp-tokens") == 0 || std::strcmp(argv[i], "--doom-temp-tokens") == 0) && i + 1 < argc) {
            doom_temp_tokens = std::atoi(argv[++i]); cli_set_doom_temp_tokens = true;
        } else if (std::strcmp(argv[i], "--thanatos-min-think-after-escape") == 0 && i + 1 < argc) {
            doom_min_think_after = std::atoi(argv[++i]); cli_set_doom_min_think_after = true;
        } else if (std::strcmp(argv[i], "--thanatos-rollback-step") == 0 && i + 1 < argc) {
            doom_rollback_step = std::atoi(argv[++i]); cli_set_doom_rollback_step = true;
        } else if ((std::strcmp(argv[i], "--thanatos-phrase") == 0 || std::strcmp(argv[i], "--doom-phrase") == 0) && i + 1 < argc) {
            thanatos_phrases.emplace_back(argv[++i]);
        } else if (std::strcmp(argv[i], "--thanatos-phrase-1") == 0 && i + 1 < argc) {
            thanatos_phrase_slots[0] = argv[++i];
        } else if (std::strcmp(argv[i], "--thanatos-phrase-2") == 0 && i + 1 < argc) {
            thanatos_phrase_slots[1] = argv[++i];
        } else if (std::strcmp(argv[i], "--thanatos-phrase-3") == 0 && i + 1 < argc) {
            thanatos_phrase_slots[2] = argv[++i];
        } else {
            if (std::strcmp(argv[i], "--pantheon-effort") == 0 || std::strncmp(argv[i], "--pantheon-effort=", 18) == 0) {
                cli_set_pantheon_effort = true;
            }
            fwd_argv.push_back(argv[i]);
        }
    }

    if (const char * env_port = std::getenv("PORT")) {
        if (env_port[0] != '\0') port = std::atoi(env_port);
    }

    common_params params;
    params.warmup = false;
    if (!common_params_parse((int) fwd_argv.size(), fwd_argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);

    // Load optional Pantheon sidecar & resolve baked defaults
    std::unique_ptr<llama_pantheon> pantheon;
    llama_pantheon_effort effort = parse_effort(params.pantheon_effort);
    if (!params.pantheon_path.empty() && !(cli_set_pantheon_effort && effort == LLAMA_PANTHEON_EFFORT_OFF)) {
        pantheon = llama_pantheon::load(params.pantheon_path);
        if (!pantheon) {
            std::fprintf(stderr, "error: failed to load pantheon sidecar '%s'\n", params.pantheon_path.c_str());
            return 1;
        }
        if (!cli_set_pantheon_effort && pantheon->defaults().has_effort) {
            effort = pantheon->defaults().effort;
        }
        if (effort == LLAMA_PANTHEON_EFFORT_OFF) {
            pantheon.reset();
        }
    }

    const bool cli_set_temp = (params.sampling.user_sampling_config & common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TEMP) != 0;

    llama_pantheon_gen_config base_gcfg;
    if (pantheon) {
        pantheon->apply_defaults(base_gcfg);
    }
    base_gcfg.effort = effort;
    base_gcfg.temp   = (!cli_set_temp && pantheon && pantheon->defaults().has_temp)
                           ? pantheon->defaults().temp
                           : params.sampling.temp;
    base_gcfg.top_p            = params.sampling.top_p;
    base_gcfg.top_k            = params.sampling.top_k;
    base_gcfg.presence_penalty = params.sampling.penalty_present;
    base_gcfg.seed             = params.sampling.seed;
    if (cli_set_rw_temp_mode)         { base_gcfg.rw_temp_mode             = parse_rw_temp_mode(rw_temp_mode_str); }
    if (cli_set_rw_temp_val)          { base_gcfg.rw_temp_val              = rw_temp_val; }
    if (cli_set_rw_temp_window)       { base_gcfg.rw_temp_window           = rw_temp_window; }
    if (cli_set_rw_temp_min_rw)       { base_gcfg.rw_temp_min_rw           = rw_temp_min_rw; }
    if (cli_set_rw_temp_burst_fr)     { base_gcfg.rw_temp_burst_frac       = rw_temp_burst_fr; }
    if (cli_set_rw_temp_cooloff_mult) { base_gcfg.rw_temp_cooloff_mult     = rw_temp_cooloff_mult; }
    if (cli_set_rw_temp_step_offset)  { base_gcfg.rw_temp_step_offset      = rw_temp_step_offset; }
    if (cli_set_norw_think_temp)      { base_gcfg.norw_think_temp          = norw_think_temp; }
    if (cli_set_rw_temp_cool_think)   { base_gcfg.rw_temp_cool_after_think = rw_temp_cool_think; }
    if (cli_set_code_struct)          { base_gcfg.code_struct_boundaries   = code_struct_boundaries; }
    if (cli_set_code_splice)          { base_gcfg.code_splice              = code_splice; }
    if (cli_set_code_splice_only)     { base_gcfg.code_splice_only         = code_splice_only; }
    if (cli_set_code_strict_guard)    { base_gcfg.code_strict_guard        = code_strict_guard; }
    if (cli_set_code_max_rewinds)     { base_gcfg.code_max_rewinds         = code_max_rewinds; }
    if (cli_set_code_rewind_alpha)    { base_gcfg.code_rewind_alpha        = code_rewind_alpha; }
    base_gcfg.pre_thr               = pantheon_pre_thr;
    base_gcfg.onset_thr             = pantheon_onset_thr;
    if (cli_set_doom_catch)           { base_gcfg.doom_catch                  = doom_catch; }
    if (cli_set_doom_kmer_len)        { base_gcfg.doom_kmer_len               = doom_kmer_len; }
    if (cli_set_doom_window)          { base_gcfg.doom_window                 = doom_window; }
    if (cli_set_doom_kmer_repeats)    { base_gcfg.doom_kmer_repeats           = doom_kmer_repeats; }
    if (cli_set_doom_min_span)        { base_gcfg.doom_min_span               = doom_min_span; }
    if (cli_set_doom_sat_ratio)       { base_gcfg.doom_sat_ratio              = doom_sat_ratio; }
    if (cli_set_doom_max_escapes)     { base_gcfg.doom_max_escapes            = doom_max_escapes; }
    if (cli_set_doom_temp)            { base_gcfg.doom_temp                   = doom_temp; }
    if (cli_set_doom_temp_tokens)     { base_gcfg.doom_temp_tokens            = doom_temp_tokens; }
    if (cli_set_doom_min_think_after) { base_gcfg.doom_min_think_after_escape = doom_min_think_after; }
    if (cli_set_doom_rollback_step)   { base_gcfg.doom_rollback_step          = doom_rollback_step; }
    base_gcfg.thanatos_phrases      = thanatos_phrases;
    base_gcfg.thanatos_phrase_slots = thanatos_phrase_slots;

    auto llama_init = common_init_from_params(params);
    llama_model *   model = llama_init->model();
    llama_context * ctx   = llama_init->context();
    if (!model || !ctx) {
        std::fprintf(stderr, "error: failed to load model/context\n");
        return 1;
    }
    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const uint32_t      n_ctx   = llama_n_ctx(ctx);
    const std::string   model_id = !alias.empty() ? alias : basename_no_ext(params.model.path);
    const bool          has_loop = !params.loop_adapter_path.empty();

    std::fprintf(stderr,
        "[pantheon-server] model='%s' n_ctx=%u loop=%d pantheon=%d effort=%s temp=%.2f rw_temp=%s thanatos=%d\n",
        model_id.c_str(), n_ctx, (int) has_loop, (int) (pantheon != nullptr),
        effort_name(base_gcfg.effort), base_gcfg.temp, rw_temp_mode_name(base_gcfg.rw_temp_mode),
        (int) base_gcfg.doom_catch);

    std::mutex gen_mtx;
    std::atomic<uint64_t> req_counter{0};

    httplib::Server svr;
    g_srv_ptr = &svr;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    auto add_cors = [](httplib::Response & res) {
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Headers", "Authorization, Content-Type");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    };

    auto check_auth = [&](const httplib::Request & req, httplib::Response & res) -> bool {
        if (api_key.empty()) return true;
        const std::string hdr = req.get_header_value("Authorization");
        if (hdr == "Bearer " + api_key) return true;
        res.status = 401;
        res.set_content(R"({"error":{"message":"Unauthorized","type":"auth_error"}})", "application/json");
        return false;
    };

    svr.Options(R"(.*)", [&](const httplib::Request &, httplib::Response & res) {
        add_cors(res);
        res.status = 204;
    });

    svr.Get("/", [&](const httplib::Request &, httplib::Response & res) {
        res.set_content(kIndexHtml, "text/html; charset=utf-8");
    });

    svr.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
        add_cors(res);
        json h = {
            {"status", "ok"},
            {"model", model_id},
            {"n_ctx", n_ctx},
            {"loop", has_loop},
            {"pantheon", pantheon != nullptr},
            {"effort", effort_name(base_gcfg.effort)},
            {"thanatos", base_gcfg.doom_catch},
        };
        res.set_content(h.dump(), "application/json");
    });

    auto handle_models = [&](const httplib::Request & req, httplib::Response & res) {
        add_cors(res);
        if (!check_auth(req, res)) return;
        json body = {
            {"object", "list"},
            {"data", json::array({
                {
                    {"id", model_id},
                    {"object", "model"},
                    {"created", (int64_t) std::time(nullptr)},
                    {"owned_by", "bicameral"},
                }
            })}
        };
        res.set_content(body.dump(), "application/json");
    };
    svr.Get("/v1/models", handle_models);
    svr.Get("/models", handle_models);

    auto handle_chat = [&](const httplib::Request & req, httplib::Response & res) {
        add_cors(res);
        if (!check_auth(req, res)) return;

        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json({{"error", {{"message", std::string("Invalid JSON: ") + e.what()}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
            return;
        }
        if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
            res.status = 400;
            res.set_content(R"({"error":{"message":"Missing non-empty 'messages' array","type":"invalid_request_error"}})", "application/json");
            return;
        }

        const bool thinking = body.value("thinking", true);
        const bool stream   = body.value("stream", false);

        llama_pantheon_gen_config gcfg = base_gcfg;
        gcfg.thinking = thinking;
        if (body.contains("temperature") && body["temperature"].is_number()) {
            gcfg.temp = body["temperature"].get<float>();
        }
        if (body.contains("top_p") && body["top_p"].is_number()) {
            gcfg.top_p = body["top_p"].get<float>();
        }
        if (body.contains("top_k") && body["top_k"].is_number_integer()) {
            gcfg.top_k = body["top_k"].get<int32_t>();
        }
        if (body.contains("presence_penalty") && body["presence_penalty"].is_number()) {
            gcfg.presence_penalty = body["presence_penalty"].get<float>();
        }
        if (body.contains("seed") && body["seed"].is_number_integer()) {
            gcfg.seed = (uint32_t) body["seed"].get<int64_t>();
        }
        if (body.contains("thanatos") && body["thanatos"].is_boolean()) {
            gcfg.doom_catch = body["thanatos"].get<bool>();
        }
        const llama_pantheon * active_pantheon = pantheon.get();
        if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
            gcfg.effort = parse_effort(body["reasoning_effort"].get<std::string>());
            if (gcfg.effort == LLAMA_PANTHEON_EFFORT_OFF) active_pantheon = nullptr;
        } else if (body.contains("effort") && body["effort"].is_string()) {
            gcfg.effort = parse_effort(body["effort"].get<std::string>());
            if (gcfg.effort == LLAMA_PANTHEON_EFFORT_OFF) active_pantheon = nullptr;
        }

        const std::string prompt_str = build_chatml_prompt(body["messages"], thinking);
        const auto prompt_toks = tokenize_prompt(vocab, prompt_str);
        if (prompt_toks.empty() || prompt_toks.size() + 32 >= n_ctx) {
            res.status = 400;
            res.set_content(R"({"error":{"message":"Prompt empty or exceeds context length","type":"invalid_request_error"}})", "application/json");
            return;
        }

        int32_t req_max = default_max_new;
        if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number_integer()) {
            req_max = body["max_completion_tokens"].get<int32_t>();
        } else if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
            req_max = body["max_tokens"].get<int32_t>();
        }
        const int32_t avail = std::max<int32_t>(1, (int32_t) n_ctx - (int32_t) prompt_toks.size() - 16);
        gcfg.max_new = std::clamp(req_max, 1, avail);

        if (has_loop) {
            gcfg.on_think_changed = [ctx](bool in_think) {
                llama_loop_set_in_think(ctx, in_think);
            };
            gcfg.on_step_telemetry_full = [ctx](int32_t & passes, bool & skipped, float & halt_prob, float & step_norm) {
                passes    = llama_loop_last_passes(ctx);
                skipped   = llama_loop_last_skipped(ctx);
                halt_prob = llama_loop_last_halt_prob(ctx);
                step_norm = llama_loop_last_step_norm(ctx);
            };
        }

        const uint64_t    rid     = ++req_counter;
        const int64_t     created = (int64_t) std::time(nullptr);
        const std::string cmpl_id = "chatcmpl-bicameral-" + std::to_string(rid);

        auto build_tel = [&](const llama_pantheon_gen_result & gres) -> json {
            const double tok_s = gres.elapsed_ms > 0.0 ? (1000.0 * (double) gres.total_fwd_steps / gres.elapsed_ms) : 0.0;
            const double avg_p = gres.total_fwd_steps > 0 ? ((double) gres.sum_passes / (double) gres.total_fwd_steps) : 1.0;
            return json{
                {"top_domain", gres.top_domain},
                {"n_tokens", (int) gres.tokens.size()},
                {"total_fwd_steps", gres.total_fwd_steps},
                {"peak_kv", gres.peak_kv},
                {"n_rewinds", gres.n_rewinds},
                {"closed_think", gres.closed_think},
                {"closed_by_delphi", gres.closed_by_delphi},
                {"close_delphi_prob", gres.close_delphi_prob},
                {"doom_escapes", gres.n_doom_escapes},
                {"closed_by_doomloop", gres.closed_by_doomloop},
                {"stopped_by_thanatos_answer", gres.stopped_by_thanatos_answer},
                {"avg_passes", avg_p},
                {"t1_skips", gres.n_t1_skips},
                {"elapsed_ms", gres.elapsed_ms},
                {"tok_per_s", tok_s},
            };
        };

        if (!stream) {
            llama_pantheon_gen_result gres;
            {
                std::lock_guard<std::mutex> lk(gen_mtx);
                gres = llama_pantheon_generate(ctx, model, active_pantheon, prompt_toks, gcfg);
            }
            std::string think_txt, ans_txt;
            split_think_and_answer(gres.text, thinking, think_txt, ans_txt);
            const std::string fin = (gres.finish_reason == "stop") ? "stop" : "length";
            json msg = {
                {"role", "assistant"},
                {"content", ans_txt},
            };
            if (!think_txt.empty()) {
                msg["reasoning_content"] = think_txt;
            }
            json out = {
                {"id", cmpl_id},
                {"object", "chat.completion"},
                {"created", created},
                {"model", model_id},
                {"choices", json::array({
                    {
                        {"index", 0},
                        {"message", msg},
                        {"finish_reason", fin},
                    }
                })},
                {"usage", {
                    {"prompt_tokens", (int) prompt_toks.size()},
                    {"completion_tokens", (int) gres.tokens.size()},
                    {"total_tokens", (int) (prompt_toks.size() + gres.tokens.size())},
                }},
                {"x_bicameral", build_tel(gres)},
            };
            res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
            return;
        }

        // OpenAI SSE streaming response
        res.set_header("X-Accel-Buffering", "no");
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider(
            "text/event-stream",
            [&, gcfg, active_pantheon, prompt_toks, cmpl_id, created, build_tel](size_t, httplib::DataSink & sink) mutable -> bool {
                std::lock_guard<std::mutex> lk(gen_mtx);

                auto send_sse = [&](const json & chunk) -> bool {
                    std::string s = "data: " + chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                    return sink.write(s.data(), s.size());
                };

                // Initial role chunk
                if (!send_sse({
                    {"id", cmpl_id},
                    {"object", "chat.completion.chunk"},
                    {"created", created},
                    {"model", model_id},
                    {"choices", json::array({{{"index", 0}, {"delta", {{"role", "assistant"}}}, {"finish_reason", nullptr}}})},
                })) {
                    sink.done();
                    return false;
                }

                gcfg.on_piece = [&](const std::string & piece, bool in_think, const char * event) -> bool {
                    if (g_stop_requested.load()) return false;
                    if (event != nullptr) {
                        std::string note;
                        if (std::strcmp(event, "rewind") == 0)               note = "\n[Pantheon rewind]\n";
                        else if (std::strcmp(event, "code_splice") == 0)     note = "\n[Pantheon code splice]\n";
                        else if (std::strcmp(event, "thanatos_escape") == 0) note = "\n[Thanatos escape]\n";
                        else if (std::strcmp(event, "thanatos_close") == 0)  note = "\n[Thanatos close]\n";
                        else if (std::strcmp(event, "delphi_close") == 0)    note = "\n[Delphi converged]\n";
                        if (!note.empty()) {
                            return send_sse({
                                {"id", cmpl_id},
                                {"object", "chat.completion.chunk"},
                                {"created", created},
                                {"model", model_id},
                                {"choices", json::array({{{"index", 0}, {"delta", {{"reasoning_content", note}}}, {"finish_reason", nullptr}}})},
                                {"x_bicameral_event", event},
                            });
                        }
                        return true;
                    }
                    if (piece.empty()) return true;
                    json delta = in_think ? json{{"reasoning_content", piece}} : json{{"content", piece}};
                    return send_sse({
                        {"id", cmpl_id},
                        {"object", "chat.completion.chunk"},
                        {"created", created},
                        {"model", model_id},
                        {"choices", json::array({{{"index", 0}, {"delta", delta}, {"finish_reason", nullptr}}})},
                    });
                };

                const auto gres = llama_pantheon_generate(ctx, model, active_pantheon, prompt_toks, gcfg);
                const std::string fin = (gres.finish_reason == "stop") ? "stop" : "length";
                send_sse({
                    {"id", cmpl_id},
                    {"object", "chat.completion.chunk"},
                    {"created", created},
                    {"model", model_id},
                    {"choices", json::array({{{"index", 0}, {"delta", json::object()}, {"finish_reason", fin}}})},
                    {"usage", {
                        {"prompt_tokens", (int) prompt_toks.size()},
                        {"completion_tokens", (int) gres.tokens.size()},
                        {"total_tokens", (int) (prompt_toks.size() + gres.tokens.size())},
                    }},
                    {"x_bicameral", build_tel(gres)},
                });
                const char * done_str = "data: [DONE]\n\n";
                sink.write(done_str, std::strlen(done_str));
                sink.done();
                return true;
            });
    };
    svr.Post("/v1/chat/completions", handle_chat);
    svr.Post("/chat/completions", handle_chat);

    std::fprintf(stderr, "[pantheon-server] listening on http://%s:%d (UI: /, OpenAI API: /v1/chat/completions)\n", host.c_str(), port);
    if (!svr.listen(host.c_str(), port)) {
        std::fprintf(stderr, "error: failed to bind %s:%d\n", host.c_str(), port);
        llama_backend_free();
        return 1;
    }

    llama_backend_free();
    return 0;
}
