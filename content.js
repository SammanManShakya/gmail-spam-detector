console.log("[Gmail Spam Checker] content script loaded");

/* ==========================
   BADGE (FAB) HELPERS
========================== */
function ensureFab() {
  let fab = document.querySelector(".nb-fab");
  if (!fab) {
    fab = document.createElement("div");
    fab.className = "nb-fab nb-neut";
    fab.textContent = "…";
    fab.title = "Analyzing…";
    document.body.appendChild(fab);
  }
  // Force top-right overlay
  fab.style.left = "auto";
  fab.style.right = "16px";
  fab.style.top = "16px";
  return fab;
}

function removeFab() {
  const fab = document.querySelector(".nb-fab");
  if (fab) fab.remove();
}

function mountFab(pSpam, state) {
  const fab = ensureFab();

  // Reset state classes
  fab.classList.remove("nb-ok", "nb-warn", "nb-neut");

  if (state === "error") {
    fab.classList.add("nb-neut");
    fab.textContent = "ERR";
    fab.title = "Error running classifier";
  } else if (state === "loading") {
    fab.classList.add("nb-neut");
    fab.textContent = "…";
    fab.title = "Analyzing…";
  } else {
    const isSpam = pSpam >= 0.5;
    fab.classList.add(isSpam ? "nb-warn" : "nb-ok");
    fab.textContent = isSpam ? "SPAM" : "OK";
    fab.title = `${isSpam ? "SPAM" : "Not spam"} • ${(pSpam * 100).toFixed(1)}%`;
  }

  // Pop animation
  fab.classList.remove("nb-pulse");
  void fab.offsetWidth;
  fab.classList.add("nb-pulse");
}

/* ==========================
   VIEW STATE / VISIBILITY
========================== */
function isEmailView() {
  // Gmail message body nodes
  return !!document.querySelector("div.a3s");
}

function updateFabVisibility() {
  if (isEmailView()) {
    // Do nothing: FAB will be created/updated when we classify.
  } else {
    // Not in an email view → ensure FAB is gone
    removeFab();
  }
}

/* Fire custom 'locationchange' events on SPA navigation */
(function patchHistory() {
  const push = history.pushState;
  history.pushState = function (...args) {
    const ret = push.apply(this, args);
    window.dispatchEvent(new Event("locationchange"));
    return ret;
  };
  const replace = history.replaceState;
  history.replaceState = function (...args) {
    const ret = replace.apply(this, args);
    window.dispatchEvent(new Event("locationchange"));
    return ret;
  };
  window.addEventListener("popstate", () => {
    window.dispatchEvent(new Event("locationchange"));
  });
})();

window.addEventListener("locationchange", () => {
  // Navigation happened (Inbox ↔ Email ↔ Chat etc.)
  updateFabVisibility();
  // Optionally clear processed set to avoid growth:
  // processedBodies = new WeakSet(); // (uncomment if desired)
});

/* ==========================
   MODEL LOADING
========================== */
let NB_MODEL = null;
async function loadModel() {
  if (NB_MODEL) return NB_MODEL;
  const url = chrome.runtime.getURL("model/model.json");
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to load model.json: ${resp.status}`);
  NB_MODEL = await resp.json();
  console.log("[Gmail Spam Checker] model loaded");
  return NB_MODEL;
}

/* ==========================
   FEATURE EXTRACTION (JS port)
========================== */
function spambaseFeaturesFromText(text, featureOrder) {
  let s = String(text);
  if (s.length === 0) s = " ";

  const lower = s.toLowerCase();
  const tokens = (lower.match(/[A-Za-z0-9]+/g) || []);
  const tokensOrBlank = tokens.length > 0 ? tokens : [""];

  const runs = [];
  let currentRun = 0;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch >= "A" && ch <= "Z") {
      currentRun += 1;
    } else {
      if (currentRun > 0) {
        runs.push(currentRun);
        currentRun = 0;
      }
    }
  }
  if (currentRun > 0) runs.push(currentRun);

  let cap_total = 0.0, cap_longest = 0.0, cap_avg = 0.0;
  if (runs.length > 0) {
    cap_total = runs.reduce((a, b) => a + b, 0);
    cap_longest = Math.max(...runs);
    cap_avg = cap_total / runs.length;
  }

  function countCharLiteral(str, ch) { return str.split(ch).length - 1; }

  const row = [];
  const totalTokens = tokensOrBlank.length;
  const totalChars = s.length;

  for (const col of featureOrder) {
    if (col.startsWith("word_freq_")) {
      const token = col.slice("word_freq_".length);
      let count = 0;
      for (const t of tokensOrBlank) if (t === token) count += 1;
      row.push(100.0 * (count / totalTokens));
    } else if (col.startsWith("char_freq_")) {
      const charSuffix = col.slice("char_freq_".length);
      const cnt = countCharLiteral(s, charSuffix);
      row.push(100.0 * (cnt / totalChars));
    } else if (col === "capital_run_length_average") {
      row.push(cap_avg);
    } else if (col === "capital_run_length_longest") {
      row.push(cap_longest);
    } else if (col === "capital_run_length_total") {
      row.push(cap_total);
    } else {
      row.push(0.0);
    }
  }
  return row;
}

/* ==========================
   MULTINOMIAL NAIVE BAYES
========================== */
function logSumExp(arr) {
  const m = Math.max(...arr);
  let s = 0;
  for (const v of arr) s += Math.exp(v - m);
  return m + Math.log(s);
}
function predictProba(features, model) {
  const { class_log_prior: clp, feature_log_prob: flp, classes } = model;
  const scores = clp.map((base, c) => {
    let s = base;
    const row = flp[c];
    for (let i = 0; i < features.length; i++) s += features[i] * row[i];
    return s;
  });
  const lse = logSumExp(scores);
  const probs = scores.map(s => Math.exp(s - lse));
  return { classes, probs, scores };
}

/* ==========================
   GMAIL DOM INTEGRATION
========================== */
let processedBodies = new WeakSet();

function getMessageBodies(root) {
  let nodes = Array.from((root || document).querySelectorAll("div.a3s"));
  if (nodes.length === 0) {
    nodes = Array.from((root || document).querySelectorAll("[role='listitem'] div.a3s"));
  }
  return nodes.filter(n => !processedBodies.has(n));
}

async function classifyBody(bodyEl) {
  processedBodies.add(bodyEl);
  const text = (bodyEl.innerText || bodyEl.textContent || "").trim();
  if (!text) return;

  try {
    mountFab(0, "loading");
    const model = await loadModel();
    const features = spambaseFeaturesFromText(text, model.feature_order);
    const { classes, probs } = predictProba(features, model);
    const idxSpam = classes.indexOf(1);
    const pSpam = idxSpam >= 0 ? probs[idxSpam] : (probs[1] || 0);
    mountFab(pSpam);
  } catch (e) {
    console.error("[Gmail Spam Checker] Classification error:", e);
    mountFab(0, "error");
  }
}

function startObserver() {
  const obs = new MutationObserver((mutations) => {
    let found = false;
    for (const m of mutations) {
      for (const node of m.addedNodes) {
        if (!(node instanceof HTMLElement)) continue;
        if (node.classList && node.classList.contains("a3s")) {
          classifyBody(node).catch(console.error);
          found = true;
        }
        const bodies = getMessageBodies(node);
        bodies.forEach(b => { classifyBody(b).catch(console.error); found = true; });
      }
    }
    // Toggle FAB based on current view
    updateFabVisibility();
    // Safety sweep if nothing detected
    if (!found) {
      getMessageBodies(document).forEach(b => classifyBody(b).catch(console.error));
    }
  });

  obs.observe(document.body, { childList: true, subtree: true });

  // Initial state on load
  updateFabVisibility();
  getMessageBodies(document).forEach(b => classifyBody(b).catch(console.error));
}

startObserver();
