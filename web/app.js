// PaperTrail 前端（零依赖）
'use strict';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

const state = {
  docs: [],
  current: null,          // 当前文档
  convId: null,
  cards: [],
  asking: false,
  lastAnswer: null,
  summary: null,
};

// ---------------- HTTP ----------------
async function api(path, opts = {}) {
  const res = await fetch(path, { credentials: 'same-origin', ...opts });
  if (res.status === 401) { showLogin(); throw new Error('未登录'); }
  const ct = res.headers.get('content-type') || '';
  const data = ct.includes('application/json') ? await res.json() : await res.text();
  if (!res.ok) throw new Error(data.detail || data || `HTTP ${res.status}`);
  return data;
}

const post = (p, body) => api(p, {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body || {}),
});

// ---------------- 视图切换 ----------------
function showLogin() {
  $('#login-view').classList.remove('hidden');
  $('#app-view').classList.add('hidden');
}
function showApp() {
  $('#login-view').classList.add('hidden');
  $('#app-view').classList.remove('hidden');
}

// ---------------- 登录 ----------------
$('#login-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  $('#login-error').textContent = '';
  try {
    await post('/api/login', {
      username: $('#login-user').value.trim(),
      password: $('#login-pass').value,
    });
    await boot();
  } catch (err) {
    $('#login-error').textContent = err.message;
  }
});

$('#btn-logout').addEventListener('click', async () => {
  await post('/api/logout');
  showLogin();
});

// ---------------- 启动 ----------------
async function boot() {
  try {
    await api('/api/me');
  } catch { showLogin(); return; }
  showApp();
  await Promise.all([loadDocs(), loadHealth()]);
  // 支持 #doc=<id>：刷新或收藏后直接停在某篇论文上
  const m = location.hash.match(/^#doc=([0-9a-f-]{36})$/i);
  if (m) {
    try { await openDoc(m[1], false); } catch { /* 文档可能已删 */ }
  }
}

async function loadHealth() {
  try {
    const h = await api('/api/health');
    $('#model-badge').textContent = h.llm;
    $('#model-badge').title = JSON.stringify(h.config, null, 1);
    const rows = [
      ['模型', h.llm],
      ['数据库', h.db],
      ['文档', Object.entries(h.documents).map(([k, v]) => `${k}: ${v}`).join('　') || '无'],
      ['索引块数', h.index.chunks],
      ['稠密矩阵', h.index.dense_matrix_mb + ' MB'],
      ['稀疏词项', h.index.vocab_terms],
      ['重排模型', h.reranker.loaded ? (h.reranker.ok ? '已加载' : '加载失败') : '未加载（首次提问时加载）'],
      ['GPU 显存', h.index.gpu_mem_gb + ' GB'],
      ['检索参数', `top_k=${h.config.top_k}｜候选=${h.config.candidate_k}｜精排=${h.config.rerank_top_n}｜块=${h.config.chunk_tokens}/${h.config.overlap}`],
      ['拒答阈值', h.config.abstain_score],
    ];
    $('#health-box').innerHTML = rows.map(([k, v]) =>
      `<div class="hrow"><div class="k">${esc(k)}</div><div>${esc(String(v))}</div></div>`).join('');
  } catch (e) { /* 静默 */ }
}

// ---------------- 文档列表 ----------------
async function loadDocs() {
  state.docs = await api('/api/documents');
  renderDocs();
}

function renderDocs() {
  const q = $('#doc-search').value.trim().toLowerCase();
  const list = state.docs.filter(d =>
    !q || (d.title || '').toLowerCase().includes(q) ||
    (d.authors || '').toLowerCase().includes(q));
  const box = $('#doc-list');
  if (!list.length) {
    box.innerHTML = `<p class="muted" style="padding:12px;font-size:12.5px">没有匹配的论文</p>`;
    return;
  }
  box.innerHTML = list.map(d => {
    const st = d.status;
    const label = { ready: '可问答', processing: '处理中', uploaded: '待处理', failed: '失败' }[st] || st;
    return `<div class="doc-item ${state.current?.id === d.id ? 'active' : ''}" data-id="${d.id}">
      <div class="t">${esc(d.title)}</div>
      <div class="m">
        <span class="dot ${st}"></span>
        <span>${esc(String(d.pub_year || '—'))}</span>
        <span>·</span><span>${label}</span>
        ${d.chunk_count ? `<span>·</span><span>${d.chunk_count} 块</span>` : ''}
      </div>
    </div>`;
  }).join('');
  $$('.doc-item', box).forEach(el =>
    el.addEventListener('click', () => openDoc(el.dataset.id)));
}

$('#doc-search').addEventListener('input', renderDocs);

// ---------------- 打开文档 ----------------
async function openDoc(id, pushHash = true) {
  const doc = await api(`/api/documents/${id}`);
  state.current = doc;
  state.convId = null;
  state.summary = null;
  state.lastAnswer = null;
  if (pushHash && location.hash !== `#doc=${id}`) {
    history.replaceState(null, '', `#doc=${id}`);
  }
  renderDocs();
  $('#doc-empty').classList.add('hidden');
  $('#doc-detail').classList.remove('hidden');
  $('#doc-title').textContent = doc.title;
  const meta = [doc.authors, doc.pub_year, doc.venue,
    doc.page_count ? `${doc.page_count} 页` : null,
    doc.chunk_count ? `${doc.chunk_count} 块` : null,
    doc.doi ? `DOI ${doc.doi}` : null].filter(Boolean).join('　·　');
  $('#doc-meta').textContent = meta;
  $('#btn-pdf').href = `/api/documents/${id}/pdf`;
  $('#summary-box').classList.add('hidden');
  $('#summary-box').innerHTML = '';
  $('#chat-stream').innerHTML = '';

  if (doc.status === 'failed') {
    addSystemMsg(`这篇解析失败：${doc.error_message || '未知原因'}`);
  } else if (doc.status !== 'ready') {
    addSystemMsg('正在解析和建索引，稍等几秒后刷新列表再看状态。');
  }
}

$('#btn-delete').addEventListener('click', async () => {
  if (!state.current) return;
  if (!confirm(`删除《${state.current.title}》及其所有对话、卡片？`)) return;
  await api(`/api/documents/${state.current.id}`, { method: 'DELETE' });
  state.current = null;
  $('#doc-detail').classList.add('hidden');
  $('#doc-empty').classList.remove('hidden');
  await loadDocs();
});

// ---------------- 速读 ----------------
$('#btn-summary').addEventListener('click', async () => {
  if (!state.current) return;
  const box = $('#summary-box');
  box.classList.remove('hidden');
  box.innerHTML = `<p class="think spin">正在通读全文并生成速读…</p>`;
  try {
    const r = await api(`/api/documents/${state.current.id}/summary`, { method: 'POST' });
    state.summary = r;
    box.innerHTML = renderSummary(r);
  } catch (e) {
    box.innerHTML = `<p class="error">${esc(e.message)}</p>`;
  }
});

function renderSummary(r) {
  const s = r.summary || {};
  const rows = [['研究问题', s.problem], ['核心方法', s.method],
    ['实验结果', s.results], ['局限', s.limitations], ['一句话结论', s.takeaway]];
  const body = rows.filter(([, v]) => v).map(([k, v]) =>
    `<div class="sum-row"><div class="k">${k}</div><div class="v">${md(String(v), r.citations)}</div></div>`).join('');
  const raw = s.raw ? `<div class="sum-row"><div class="k">原文</div><div class="v">${esc(s.raw)}</div></div>` : '';
  return `<h3>论文速读</h3>${body || raw}`;
}

// ---------------- 对话 ----------------
function addSystemMsg(text) {
  const el = document.createElement('div');
  el.className = 'msg';
  el.innerHTML = `<div class="avatar">i</div><div class="body"><div class="text muted">${esc(text)}</div></div>`;
  $('#chat-stream').appendChild(el);
}

function addUserMsg(text) {
  const el = document.createElement('div');
  el.className = 'msg user';
  el.innerHTML = `<div class="avatar">你</div><div class="body">
     <div class="who">你</div><div class="text">${esc(text)}</div></div>`;
  $('#chat-stream').appendChild(el);
  return el;
}

function addBotMsg() {
  const el = document.createElement('div');
  el.className = 'msg bot';
  el.innerHTML = `<div class="avatar">◈</div><div class="body">
     <div class="who">PaperTrail</div>
     <div class="text"><span class="think spin">检索证据中…</span></div>
     <div class="msg-foot"></div></div>`;
  $('#chat-stream').appendChild(el);
  scrollBottom();
  return el;
}

const scrollBottom = () => {
  const m = $('.main');
  m.scrollTop = m.scrollHeight;
};

$('#btn-ask').addEventListener('click', ask);
$('#question').addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') ask();
});

async function ask() {
  if (!state.current || state.asking) return;
  const q = $('#question').value.trim();
  if (!q) return;
  if (state.current.status !== 'ready') { addSystemMsg('文档还没处理完，先等等。'); return; }

  const mode = $('input[name=mode]:checked').value;
  state.asking = true;
  $('#btn-ask').disabled = true;
  $('#question').value = '';
  addUserMsg(q);
  const bot = addBotMsg();
  const textEl = $('.text', bot);
  const footEl = $('.msg-foot', bot);

  let acc = '';
  let citations = [];
  let first = true;
  const t0 = performance.now();

  try {
    const res = await fetch(`/api/documents/${state.current.id}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'same-origin',
      body: JSON.stringify({ question: q, conversationId: state.convId, mode }),
    });
    if (res.status === 401) { showLogin(); return; }
    if (!res.ok) {
      const j = await res.json().catch(() => ({}));
      throw new Error(j.detail || `HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const chunk = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        handleSSE(chunk);
      }
    }

    function handleSSE(raw) {
      let ev = 'message', data = '';
      raw.split('\n').forEach(line => {
        if (line.startsWith('event:')) ev = line.slice(6).trim();
        else if (line.startsWith('data:')) data += line.slice(5).trim();
      });
      if (!data) return;
      let d;
      try { d = JSON.parse(data); } catch { return; }

      if (ev === 'status') {
        if (d.stage === 'retrieving') textEl.innerHTML = `<span class="think spin">检索证据中…</span>`;
        if (d.stage === 'generating') {
          textEl.innerHTML = `<span class="think spin">找到 ${d.chunks} 段证据（最高相关度 ${d.top_score}），生成中…</span>`;
        }
      } else if (ev === 'delta') {
        if (first) { textEl.innerHTML = ''; first = false; }
        acc += d;
        textEl.innerHTML = md(acc, citations);
        scrollBottom();
      } else if (ev === 'citations') {
        citations = d || [];
      } else if (ev === 'done') {
        if (d.error) {
          textEl.innerHTML = `<span class="error">生成失败：${esc(d.error)}</span>`;
        } else {
          textEl.innerHTML = md(acc, citations);
          const secs = ((performance.now() - t0) / 1000).toFixed(1);
          const badges = [];
          if (d.abstained) badges.push(`<span class="badge warn">拒答</span>`);
          if (d.uncited) badges.push(`<span class="badge err">无引用</span>`);
          if (d.invalid_citations?.length) badges.push(`<span class="badge err">无效引用 ${d.invalid_citations.join(',')}</span>`);
          badges.push(`<span class="badge">${citations.length} 条引用</span>`);
          if (d.meta?.top_score !== undefined) badges.push(`<span class="badge">相关度 ${d.meta.top_score}</span>`);
          footEl.innerHTML = `${badges.join(' ')}
            <span class="meta">${secs}s · ${d.meta?.mode || mode}</span>
            <button class="btn tiny ghost act-save">存为卡片</button>`;
          state.lastAnswer = { question: q, answer: acc, citations, abstained: d.abstained };
          $('.act-save', footEl).addEventListener('click', saveCard);
        }
      } else if (ev === 'saved') {
        state.convId = d.conversationId;
      } else if (ev === 'error') {
        textEl.innerHTML = `<span class="error">${esc(d.message)}</span>`;
      }
    }
  } catch (e) {
    textEl.innerHTML = `<span class="error">${esc(e.message)}</span>`;
  } finally {
    state.asking = false;
    $('#btn-ask').disabled = false;
    scrollBottom();
  }
}

// ---------------- 存卡片 ----------------
async function saveCard() {
  if (!state.current || !state.lastAnswer) return;
  const { question, answer, citations } = state.lastAnswer;
  try {
    await api('/api/cards', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        documentId: state.current.id, question, answer, citations,
        conversationId: state.convId,
      }),
    });
    await loadCards();
    toast('已存为知识卡片');
  } catch (e) { alert(e.message); }
}

function toast(msg) {
  const el = document.createElement('div');
  el.textContent = msg;
  el.style.cssText = 'position:fixed;left:50%;bottom:32px;transform:translateX(-50%);' +
    'background:#1f1e1c;color:#fff;padding:8px 16px;border-radius:8px;font-size:13px;z-index:99';
  document.body.appendChild(el);
  setTimeout(() => el.remove(), 1600);
}

// ---------------- 知识卡片 ----------------
async function loadCards() {
  state.cards = await api('/api/cards');
  const box = $('#card-list');
  if (!state.cards.length) {
    box.innerHTML = `<p class="muted">还没有卡片。</p>`;
    return;
  }
  box.innerHTML = state.cards.map(c => `
    <div class="kcard">
      <div class="q">${esc(c.question)}</div>
      <div class="a">${esc(c.answer)}</div>
      <div class="foot">
        <span>${esc(c.document_title || '')}</span>
        <span>·</span><span>${esc(c.created_at.slice(0, 16))}</span>
        <button class="btn tiny ghost act-del" data-id="${c.id}">删除</button>
      </div>
    </div>`).join('');
  $$('.act-del', box).forEach(b => b.addEventListener('click', async () => {
    if (!confirm('删除这张卡片？')) return;
    await api(`/api/cards/${b.dataset.id}`, { method: 'DELETE' });
    await loadCards();
  }));
}

// ---------------- 引用抽屉 ----------------
document.addEventListener('click', async (e) => {
  const chip = e.target.closest('.cite');
  if (!chip) return;
  const citeId = chip.dataset.cite;
  const c = (state.lastAnswer?.citations || state.summary?.citations || [])
    .find(x => x.id === citeId);
  if (!c) return;
  openDrawer(c);
});

async function openDrawer(c) {
  $('#drawer-title').textContent = `${c.id} · 第 ${c.pageNumber} 页`;
  $('#drawer-body').innerHTML = `
    <div class="src">${esc(c.documentTitle || '')}　p.${c.pageNumber}${c.pageEnd && c.pageEnd !== c.pageNumber ? '-' + c.pageEnd : ''}
      　相关度 ${c.score ?? '—'}</div>
    <div>${esc(c.excerpt)}</div>
    <p style="margin-top:14px"><button class="btn tiny" id="btn-page">查看该页原文</button></p>
    <div id="page-text" style="margin-top:10px"></div>`;
  $('#cite-drawer').classList.remove('hidden');
  $('#btn-page').addEventListener('click', async () => {
    try {
      const p = await api(`/api/documents/${c.documentId}/pages/${c.pageNumber}`);
      $('#page-text').innerHTML = `<div class="src">第 ${p.page_number} 页全文</div>
        <div style="white-space:pre-wrap">${esc(p.content)}</div>`;
    } catch (e) { $('#page-text').textContent = e.message; }
  });
}
$('#drawer-close').addEventListener('click', () => $('#cite-drawer').classList.add('hidden'));

// ---------------- 极简 markdown ----------------
function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, m =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[m]));
}

function md(text, citations) {
  let h = esc(text);
  // 引用角标 [S1] -> chip
  h = h.replace(/\[S(\d+)\]/g, (m, n) =>
    `<span class="cite" data-cite="S${n}" title="查看来源">${n}</span>`);
  // 行内公式 $...$ 至少别裸露成 $d_k$
  h = h.replace(/\$([^$]{1,60})\$/g, '<span class="math">$1</span>');
  // 代码块
  h = h.replace(/```([\s\S]*?)```/g, (m, c) => `<pre><code>${c.trim()}</code></pre>`);
  h = h.replace(/`([^`]+)`/g, '<code>$1</code>');
  h = h.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  // 标题
  h = h.replace(/^### (.+)$/gm, '<h3>$1</h3>').replace(/^## (.+)$/gm, '<h2>$1</h2>')
       .replace(/^# (.+)$/gm, '<h2>$1</h2>');
  // 列表
  h = h.replace(/^\s*[-*]\s+(.+)$/gm, '<li>$1</li>');
  h = h.replace(/(<li>[\s\S]*?<\/li>)(?!\s*<li>)/g, '<ul>$1</ul>');
  h = h.replace(/<\/li>\s*<li>/g, '</li><li>');
  // 段落
  h = h.split(/\n{2,}/).map(p => {
    if (/^\s*<(ul|ol|h\d|pre|li)/.test(p)) return p;
    return `<p>${p.replace(/\n/g, '<br>')}</p>`;
  }).join('');
  return h;
}

// ---------------- Tab ----------------
$$('.tab').forEach(t => t.addEventListener('click', async () => {
  $$('.tab').forEach(x => x.classList.remove('active'));
  t.classList.add('active');
  const name = t.dataset.tab;
  $('#pane-library').classList.toggle('hidden', name !== 'library');
  $('#pane-cards').classList.toggle('hidden', name !== 'cards');
  $('#pane-system').classList.toggle('hidden', name !== 'system');
  if (name === 'cards') await loadCards();
  if (name === 'system') await loadHealth();
}));

// ---------------- 导入 / 上传 ----------------
$('#btn-import').addEventListener('click', async () => {
  const b = $('#btn-import');
  b.disabled = true; b.textContent = '导入中…';
  try {
    const r = await post('/api/documents/import-zotero');
    toast(`发现 ${r.found} 篇，新增 ${r.new} 篇，后台解析中`);
    setTimeout(loadDocs, 1500);
  } catch (e) { alert(e.message); }
  finally { b.disabled = false; b.textContent = '导入 Zotero'; }
});

$('#file-input').addEventListener('change', async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append('file', f);
  fd.append('title', f.name.replace(/\.pdf$/i, ''));
  try {
    const r = await api('/api/documents/upload', { method: 'POST', body: fd });
    toast(r.duplicated ? '这篇已经导入过了' : '上传成功，开始解析');
    setTimeout(loadDocs, 1200);
  } catch (err) { alert(err.message); }
  e.target.value = '';
});

// 定时刷新处理中的文档
setInterval(async () => {
  if (!state.docs.some(d => d.status === 'processing' || d.status === 'uploaded')) return;
  await loadDocs();
  if (state.current) {
    const cur = state.docs.find(d => d.id === state.current.id);
    if (cur && cur.status === 'ready' && state.current.status !== 'ready') {
      state.current.status = 'ready';
      $('#chat-stream').innerHTML = '';
      toast('解析完成，可以开始提问了');
    }
  }
}, 4000);

boot();
