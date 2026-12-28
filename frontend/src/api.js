export function extractErrMsg(obj, status) {
  if (obj) {
    if (typeof obj.message === 'string' && obj.message) return obj.message
    if (obj.detail) {
      if (typeof obj.detail === 'string') return obj.detail
      if (Array.isArray(obj.detail)) return obj.detail.map(d => d.msg || JSON.stringify(d)).join('；')
      if (obj.detail.message) return obj.detail.message
    }
  }
  return `请求失败（HTTP ${status}）`
}

async function requestJson(url, options = {}) {
  const resp = await fetch(url, options)
  const data = await resp.json().catch(() => null)
  if (!resp.ok) throw new Error(extractErrMsg(data, resp.status))
  return data
}

export async function fetchOverview(refresh = false) {
  return requestJson('/api/overview' + (refresh ? '?refresh=1' : ''))
}

export async function fetchLLMConfig(refresh = false) {
  return requestJson('/api/llm/config' + (refresh ? '?refresh=1' : ''))
}

export async function testLLMConfig(payload) {
  return requestJson('/api/llm/test', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  })
}

export async function saveLLMConfig(payload) {
  return requestJson('/api/llm/config', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  })
}

export async function fetchIngestJob(jobId) {
  return requestJson('/ingest/' + encodeURIComponent(jobId))
}

/**
 * 流式调用 /chat（SSE），后端事件顺序：references -> delta* -> (error) -> done
 * callbacks: onReferences(data), onDelta(text), onError(data), onDone(data)
 */
export async function streamChat(payload, callbacks, signal) {
  const resp = await fetch('/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...payload, mode: 'stream' }),
    signal
  })
  if (!resp.ok) {
    const errObj = await resp.json().catch(() => null)
    throw new Error(extractErrMsg(errObj, resp.status))
  }
  const reader = resp.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buf = ''

  function handleBlock(block) {
    let ev = 'message'
    let dataStr = ''
    for (const rawLine of block.split(/\r?\n/)) {
      const line = rawLine.trimEnd()
      if (line.startsWith('event:')) ev = line.slice(6).trim()
      else if (line.startsWith('data:')) dataStr += line.slice(5).trim()
    }
    if (!dataStr) return
    let data = {}
    try { data = JSON.parse(dataStr) } catch (e) { return }
    if (ev === 'references' && callbacks.onReferences) callbacks.onReferences(data)
    else if (ev === 'delta' && callbacks.onDelta) callbacks.onDelta(data.text || '')
    else if (ev === 'error') {
      if (callbacks.onError) callbacks.onError(data)
      else throw new Error(data.message || '服务返回错误事件')
    } else if (ev === 'done' && callbacks.onDone) callbacks.onDone(data)
  }

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })
    const parts = buf.split(/\r?\n\r?\n/)
    buf = parts.pop()
    for (const block of parts) handleBlock(block)
  }
  buf += decoder.decode()
  if (buf.trim()) handleBlock(buf)
}

export async function jsonChat(payload) {
  return requestJson('/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...payload, mode: 'json' })
  })
}

export function pageLabel(c) {
  if (c.page === undefined || c.page === null) return '页码未标注'
  if (c.page_end && c.page_end !== c.page) return `第 ${c.page}–${c.page_end} 页`
  return `第 ${c.page} 页`
}

export function providerLabel(p) {
  return p === 'api' ? '云端 API' : p === 'local' ? '本地大模型' : (p || '模型服务')
}

const KIND_LABELS = { text: '正文 PDF', table: '表格', ocr: 'OCR 识别' }
export function kindLabel(kind) {
  return KIND_LABELS[kind] || '正文'
}

/** 安全渲染纯文本答案：HTML 转义 + 粗体 + [n] 引用标记（不处理 [2017] 公文号） */
export function renderAnswerHtml(text) {
  const esc = String(text ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]))
  return esc
    .replace(/\[(\d{1,2})\]/g, (_, n) => `<span class="cite-chip" data-cite="${n}" title="点击查看引用 [${n}]">[${n}]</span>`)
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .split(/\n{2,}/)
    .map(p => `<p>${p.replace(/\n/g, '<br>')}</p>`)
    .join('')
}
