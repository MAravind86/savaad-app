/* Saavad Frontend (Static HTML + JS)
   - Loads config.json for API base, languages, and summary token presets
   - Provides summarize, translate, clear, and download actions
   - Uses Axios (via CDN) to call backend endpoints
*/

(function () {
  const state = {
    config: null,
    lastResultText: '',
    isLoading: false,
    tStart: 0
  };

  const els = {
    inputText: document.getElementById('input-text'),
    fileInput: document.getElementById('file-input'),
    fileName: document.getElementById('file-name'),
    clearBtn: document.getElementById('clear-btn'),
    summarizeBtn: document.getElementById('summarize-btn'),
    translateBtn: document.getElementById('translate-btn'),
    downloadBtn: document.getElementById('download-btn'),
    summaryLength: document.getElementById('summary-length'),
    sourceLang: document.getElementById('source-lang'),
    targetLang: document.getElementById('target-lang'),
    loading: document.getElementById('loading'),
    result: document.getElementById('result'),
    tokenCount: document.getElementById('token-count'),
    latency: document.getElementById('latency'),
    health: document.getElementById('health-indicator'),
    themeToggle: document.getElementById('theme-toggle'),
    themeIcon: document.getElementById('theme-icon')
  };

  function applyTheme(theme) {
    const root = document.documentElement;
    const isDark = theme === 'dark';
    root.classList.toggle('dark', isDark);
    if (els.themeIcon) els.themeIcon.textContent = isDark ? '☀️' : '🌙';
  }

  function initTheme() {
    const saved = localStorage.getItem('saavad-theme');
    const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    const theme = saved || (prefersDark ? 'dark' : 'light');
    applyTheme(theme);
  }

  function setLoading(loading) {
    state.isLoading = loading;
    els.loading.classList.toggle('hidden', !loading);
    els.summarizeBtn.disabled = loading;
    els.translateBtn.disabled = loading;
  }

  function updateLatency() {
    const ms = Date.now() - state.tStart;
    els.latency.textContent = ms + ' ms';
  }

  function updateTokenCount(text) {
    // naive token estimate: words
    const tokens = (text || '').trim().split(/\s+/).filter(Boolean).length;
    els.tokenCount.textContent = String(tokens);
  }

  function setResult(text) {
    state.lastResultText = text || '';
    els.result.textContent = state.lastResultText;
    els.downloadBtn.disabled = state.lastResultText.length === 0;
    updateTokenCount(state.lastResultText);
    updateLatency();
  }

  async function loadConfig() {
    const res = await fetch('./assets/config.json');
    if (!res.ok) throw new Error('Failed to load config.json');
    state.config = await res.json();
    // populate languages
    const options = (state.config.languages || []).map(l => {
      const opt = document.createElement('option');
      opt.value = l.code; opt.textContent = l.label; return opt;
    });
    els.sourceLang.replaceChildren(...options.map(o => o.cloneNode(true)));
    els.targetLang.replaceChildren(...options.map(o => o.cloneNode(true)));
    els.sourceLang.value = 'auto';
    els.targetLang.value = 'en';
  }

  async function checkHealth() {
    if (!state.config) return;
    const base = state.config.apiBaseUrl.replace(/\/$/, '');
    try {
      const { data } = await axios.get(base + '/healthcheck', { timeout: 5000 });
      els.health.textContent = 'Backend: ' + (data.status || 'ok');
      els.health.className = 'text-xs text-green-600';
    } catch (e) {
      els.health.textContent = 'Backend unreachable';
      els.health.className = 'text-xs text-red-600';
    }
  }

  function getMaxTokens() {
    const len = els.summaryLength.value;
    const map = state.config && state.config.summaryMaxTokens || {};
    return map[len] || 160;
  }

  async function summarize() {
    const text = els.inputText.value.trim();
    if (!text) return;
    setLoading(true);
    state.tStart = Date.now();
    const base = state.config.apiBaseUrl.replace(/\/$/, '');
    try {
      const payload = {
        text,
        max_tokens: getMaxTokens(),
        source_lang: els.sourceLang.value !== 'auto' ? els.sourceLang.value : undefined
      };
      const { data } = await axios.post(base + '/summarize', payload, { headers: { 'Content-Type': 'application/json' } });
      setResult(data.summary || '');
    } catch (e) {
      setResult('Error: ' + (e?.response?.data?.detail || e.message));
    } finally {
      setLoading(false);
    }
  }

  async function translate() {
    const text = els.inputText.value.trim() || state.lastResultText;
    if (!text) return;
    const target = els.targetLang.value;
    const source = els.sourceLang.value !== 'auto' ? els.sourceLang.value : undefined;
    setLoading(true);
    state.tStart = Date.now();
    const base = state.config.apiBaseUrl.replace(/\/$/, '');
    try {
      const payload = { text, target_lang: target, source_lang: source };
      const { data } = await axios.post(base + '/translate', payload, { headers: { 'Content-Type': 'application/json' } });
      setResult(data.translation || '');
    } catch (e) {
      setResult('Error: ' + (e?.response?.data?.detail || e.message));
    } finally {
      setLoading(false);
    }
  }

  function clearAll() {
    els.inputText.value = '';
    els.fileInput.value = '';
    els.fileName.textContent = '';
    setResult('');
    els.latency.textContent = '–';
    els.tokenCount.textContent = '–';
  }

  function downloadResult() {
    if (!state.lastResultText) return;
    const blob = new Blob([state.lastResultText], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = 'saavad-result.txt';
    document.body.appendChild(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(url); a.remove(); }, 0);
  }

  async function extractPdfText(file) {
    const buf = await file.arrayBuffer();
    const pdf = await pdfjsLib.getDocument({ data: buf }).promise;
    let fullText = '';
    for (let i = 1; i <= pdf.numPages; i++) {
      const page = await pdf.getPage(i);
      const content = await page.getTextContent();
      const strings = content.items.map(it => it.str).filter(Boolean);
      fullText += strings.join(' ') + '\n\n';
    }
    return fullText.trim();
  }

  async function handleFileChange(ev) {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    els.fileName.textContent = file.name;
    try {
      const isPdf = /\.pdf$/i.test(file.name) || file.type === 'application/pdf';
      if (isPdf && window['pdfjsLib']) {
        els.result.textContent = '';
        const text = await extractPdfText(file);
        els.inputText.value = text;
        updateTokenCount(text);
        return;
      }
      // Fallback for text-like files
      const reader = new FileReader();
      reader.onload = function () {
        const content = typeof reader.result === 'string' ? reader.result : '';
        els.inputText.value = content;
        updateTokenCount(content);
      };
      reader.readAsText(file);
    } catch (e) {
      console.error('File read error:', e);
      els.result.textContent = 'Could not read file. Please try another document.';
    }
  }

  // Event wiring
  function bindEvents() {
    els.fileInput.addEventListener('change', handleFileChange);
    els.clearBtn.addEventListener('click', clearAll);
    els.summarizeBtn.addEventListener('click', summarize);
    els.translateBtn.addEventListener('click', translate);
    els.downloadBtn.addEventListener('click', downloadResult);
    if (els.themeToggle) {
      els.themeToggle.addEventListener('click', function () {
        const isDark = document.documentElement.classList.contains('dark');
        const next = isDark ? 'light' : 'dark';
        localStorage.setItem('saavad-theme', next);
        applyTheme(next);
      });
    }
  }

  // Bootstrap
  (async function init() {
    bindEvents();
    initTheme();
    try {
      await loadConfig();
    } catch (e) {
      els.health.textContent = 'Config error';
      els.health.className = 'text-xs text-red-600';
      console.error(e);
    }
    checkHealth();
  })();
})();


