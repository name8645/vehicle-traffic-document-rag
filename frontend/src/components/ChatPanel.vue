<template>
  <div class="chat-panel">
    <div class="chat-scroll" ref="scrollRef">
      <div class="chat-inner">
        <div v-if="!messages.length" class="welcome">
          <div class="welcome-icon">交</div>
          <h2>车辆 / 交管文档智能问答</h2>
          <p>严格基于库内法规与随问题附加的文件内容作答并标注出处；支持在输入框内直接上传图片、文档、音频和视频，也可切换「上传并入库」把文档写入知识库。</p>
          <div class="preset-grid">
            <el-card
              v-for="(p, i) in presets"
              :key="i"
              shadow="hover"
              class="preset-card"
              @click="usePreset(p.q)"
            >
              <div class="preset-tag">{{ p.tag }}</div>
              <div class="preset-q">{{ p.q }}</div>
            </el-card>
          </div>
        </div>

        <template v-for="msg in messages" :key="msg.id">
          <div v-if="msg.role === 'user'" class="msg-user">
            <div class="msg-user-bubble">
              <div v-if="msg.attachments && msg.attachments.length" class="msg-user-attachments">
                <span v-for="a in msg.attachments" :key="a.attachment_id" class="user-att-chip" :title="a.attachment_id">附件 · {{ a.filename }}</span>
              </div>
              <div>{{ msg.text }}</div>
            </div>
          </div>

          <el-card v-else class="msg-ai" shadow="never" :body-style="{ padding: '18px 22px' }">
            <div class="ai-head">
              <span class="ai-name">交管知识库助手</span>
              <el-tag
                v-for="(t, i) in msgTags(msg)"
                :key="i"
                :type="t.type"
                size="small"
                effect="light"
                :title="t.hint || ''"
              >{{ t.label }}</el-tag>
              <span class="ai-meta">{{ metaText(msg) }}</span>
            </div>

            <div class="ai-body">
              <ol v-if="msg.steps && msg.steps.length" class="agent-steps" data-testid="agent-steps">
                <li v-for="(s, i) in msg.steps" :key="i">{{ s }}</li>
              </ol>
              <div v-if="msg.loading && !msg.text" class="loading-box">
                <el-icon class="is-loading" :size="18"><Loading /></el-icon>
                <span>{{ msg.phase }}</span>
              </div>
              <div
                v-if="msg.text"
                class="answer-html"
                :class="{ 'streaming-cursor': msg.loading }"
                v-html="renderAnswerHtml(msg.text)"
                @click="onAnswerClick($event, msg)"
              ></div>
              <el-alert
                v-if="msg.error"
                :title="'调用失败：' + msg.error"
                :description="errorTip"
                type="error"
                :closable="false"
                show-icon
                style="margin-top:8px"
              />
            </div>

            <div v-if="msg.citations.length" class="refs-section">
              <el-button link class="refs-toggle" @click="msg.showRefs = !msg.showRefs">
                <el-icon><component :is="msg.showRefs ? ArrowDown : ArrowRight" /></el-icon>
                参考来源与原文出处（共 {{ msg.citations.length }} 条，点击答案中的 [编号] 可直接定位）
              </el-button>
              <div v-show="msg.showRefs" class="refs-list">
                <div
                  v-for="c in msg.citations"
                  :key="c.chunk_id"
                  :id="`cite-${msg.id}-${c.index}`"
                  class="ref-card"
                  :class="{ 'ref-highlight': msg.highlightIdx === c.index }"
                >
                  <div class="ref-head">
                    <span class="ref-num">[{{ c.index }}]</span>
                    <span class="ref-title">{{ c.title || c.doc_id }}</span>
                    <el-tag size="small" effect="plain">{{ kindLabel(c.kind, c.doc_id) }}</el-tag>
                    <el-tag size="small" effect="plain">{{ pageLabel(c) }}</el-tag>
                  </div>
                  <div class="ref-excerpt">{{ c.matched_quote || c.excerpt }}</div>
                  <div v-if="c.bbox && c.bbox.length === 4" class="ref-bbox" data-testid="ref-bbox">
                    <span>证据区域：</span>
                    <span class="bbox-frame">
                      <span class="bbox-rect" :style="bboxStyle(c.bbox)"></span>
                    </span>
                    <span class="bbox-coords">[{{ c.bbox.map(v => Number(v).toFixed(2)).join(', ') }}]</span>
                  </div>
                  <div v-if="c.time_span" class="ref-bbox">时间段：{{ c.time_span }}</div>
                  <div class="ref-foot">
                    <span>
                      文档编号 {{ c.doc_id }}<template v-if="c.table_id"> · 表格 {{ c.table_id }}</template>
                      · 片段 {{ (c.chunk_id || '').slice(0, 30) }}…
                    </span>
                    <el-link v-if="c.source_url" :href="c.source_url" target="_blank" type="primary">查看官方原文链接 ↗</el-link>
                    <span v-else>库内本地文档</span>
                  </div>
                </div>
              </div>
            </div>
          </el-card>
        </template>
      </div>
    </div>

    <div class="composer-wrap">
      <div
        class="composer-box"
        :class="{ 'composer-drop-over': composerDragOver }"
        :style="{ maxWidth: composerWidth + 'px' }"
        data-testid="composer-box"
        @dragenter.prevent="composerDragOver = true"
        @dragover.prevent="composerDragOver = true"
        @dragleave="onComposerDragLeave"
        @drop.prevent="onComposerDrop"
      >
        <AttachmentComposer ref="attachmentRef" @kb-ingested="emit('refresh')" />
        <el-input
          ref="inputRef"
          v-model="input"
          type="textarea"
          :autosize="{ minRows: 2, maxRows: 6 }"
          :placeholder="inputPlaceholder"
          :disabled="false"
          data-testid="chat-textarea"
          @keydown="onKeydown"
          @paste="onPaste"
        />
        <div class="composer-bar">
          <span class="composer-hint">
            已入库 {{ indexCount || 0 }} 块 · {{ modelText }}
            <template v-if="!llmReachable">（离线摘录模式）</template>
          </span>
          <div class="composer-btns">
            <button
              type="button"
              class="width-btn agent-mode-btn"
              :class="{ active: agentMode }"
              :aria-pressed="agentMode"
              data-testid="agent-mode-toggle"
              title="开启后使用 /agent/chat 执行规划与工具调用"
              @click="agentMode = !agentMode"
            >{{ agentMode ? '智能体任务：开' : '智能体任务：关' }}</button>
            <div class="width-switch" role="group" aria-label="输入框宽窄" data-testid="width-switch">
              <button
                v-for="opt in widthOptions"
                :key="opt.mode"
                type="button"
                class="width-btn"
                :class="{ active: composerWidthMode === opt.mode }"
                :aria-pressed="composerWidthMode === opt.mode"
                :data-testid="`width-${opt.mode}`"
                @click="setComposerWidth(opt.mode)"
              >{{ opt.label }}</button>
            </div>
            <el-button :disabled="loading" @click="clearMessages">清空对话</el-button>
            <el-button v-if="loading" type="danger" plain @click="stopGen">停止生成</el-button>
            <el-button v-else type="primary" color="#111827" :icon="Promotion" data-testid="send-btn" @click="send">发送</el-button>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, nextTick } from 'vue'
import { ElMessage } from 'element-plus'
import { Loading, ArrowDown, ArrowRight, Promotion } from '@element-plus/icons-vue'
import { streamChat, jsonChat, streamAgentChat, jsonAgentChat, renderAnswerHtml, pageLabel, kindLabel, providerLabel } from '../api'
import AttachmentComposer from './AttachmentComposer.vue'
import { COMPOSER_WIDTH_MODES, resolveComposerWidth } from '../composerWidth'

const props = defineProps({
  settings: { type: Object, required: true },
  indexCount: { type: Number, default: 0 },
  llm: { type: Object, default: null },
  llmReachable: { type: Boolean, default: false }
})
const emit = defineEmits(['refresh'])

const presets = [
  { tag: '驾驶证规定', q: '机动车驾驶证有效期分为哪几种？' },
  { tag: '跨页国标表格', q: '塑料占比检验的型式试验和确认检验项目要求是什么？' },
  { tag: '处罚条款', q: '醉酒驾驶营运机动车会受到什么处罚？' },
  { tag: '保险与限额', q: '机动车交通事故责任强制保险的责任限额是多少？' },
  { tag: '拒答演示 · 库外城市', q: '深圳市电动自行车登记上牌需要哪些材料？' },
  { tag: '周期规定', q: '机动车驾驶证记分周期是多长时间？' }
]

const messages = ref([])
const input = ref('')
const loading = ref(false)
const scrollRef = ref(null)
const inputRef = ref(null)
const attachmentRef = ref(null)
const composerDragOver = ref(false)
const composerWidthMode = ref('wide')
function bboxStyle(b) {
  const [x0, y0, x1, y1] = b.map(v => Math.min(1, Math.max(0, Number(v) || 0)))
  return { left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${Math.max(1, (x1 - x0) * 100)}%`, height: `${Math.max(1, (y1 - y0) * 100)}%` }
}
const agentMode = ref(false)
const widthOptions = Object.entries(COMPOSER_WIDTH_MODES).map(([mode, v]) => ({ mode, label: v.label }))
const composerWidth = computed(() => resolveComposerWidth(composerWidthMode.value))
let abortCtrl = null

function setComposerWidth(mode) {
  composerWidthMode.value = Object.prototype.hasOwnProperty.call(COMPOSER_WIDTH_MODES, mode) ? mode : 'standard'
}

function onComposerDragLeave(e) {
  if (!e.currentTarget?.contains(e.relatedTarget)) composerDragOver.value = false
}

function onComposerDrop(e) {
  composerDragOver.value = false
  attachmentRef.value?.addFiles(e.dataTransfer?.files)
}

function onPaste(e) {
  const files = Array.from(e.clipboardData?.files || [])
  if (!files.length) return
  e.preventDefault()
  attachmentRef.value?.addFiles(files)
}
let msgSeq = 0

const activeLlm = computed(() => {
  if (props.llm?.active) return props.llm.active
  return { provider: props.llm?.provider || 'local', model: props.llm?.model || '' }
})
const modelText = computed(() => `${providerLabel(activeLlm.value.provider)} · ${activeLlm.value.model || '未配置'}`)
const inputPlaceholder = computed(() => `输入交管法规问题，也可先添加图片/文档/音视频附件（Enter 发送，Shift+Enter 换行）`)
const errorTip = computed(() => {
  const a = activeLlm.value
  if (a.provider === 'api') {
    return '请确认 API 地址、密钥与网络连通性，可在左侧「模型服务」中点击「测试连接」排查。'
  }
  return `请确认本地大模型服务（${a.base_url || '默认本机 llama-server'}）与后端服务均在运行，可在左侧「模型服务」中点击「测试连接」排查。`
})

function scrollBottom() {
  nextTick(() => {
    const el = scrollRef.value
    if (el) el.scrollTop = el.scrollHeight
  })
}

function msgTags(msg) {
  const tags = []
  const m = msg.meta || {}
  if (m.agent_mode) tags.push({ type: 'primary', label: '智能体任务' })
  if (m.llm_provider) {
    tags.push({ type: 'info', label: `${providerLabel(m.llm_provider)}${m.llm_model ? ' · ' + m.llm_model : ''}` })
  }
  if (msg.stopped) tags.push({ type: 'warning', label: '已停止生成' })
  if (m.refused) {
    tags.push({
      type: 'danger',
      label: m.generation_source === 'llm_refusal' ? '模型自行拒答 · 无依据' : '无依据拒答 · 防编造'
    })
  } else if (m.degraded) {
    tags.push({ type: 'warning', label: '降级模式 · 原文摘录', hint: m.degraded_reason || '' })
  } else if (!msg.error && msg.text) {
    tags.push({ type: 'success', label: '大模型生成 · 带引用' })
  }
  const jv = m.judge_verdict
  if (!m.refused && jv === 'supported' && m.threshold_refused) {
    tags.push({ type: 'primary', label: 'LLM 判官救回（纠正阈值误拒）' })
  } else if (!m.refused && jv === 'supported') {
    tags.push({ type: 'info', label: 'LLM 判官复核 · 有据' })
  } else if (!m.refused && jv === 'unknown') {
    tags.push({ type: 'warning', label: '判官未决 · 回退阈值口径' })
  }
  return tags
}

function metaText(msg) {
  if (msg.loading && !msg.text) return '检索与判官处理中…'
  const parts = []
  if (msg.meta?.latency_ms) parts.push(`耗时 ${(msg.meta.latency_ms / 1000).toFixed(1)}s`)
  if (msg.meta?.trace_id) parts.push(`追踪号 ${msg.meta.trace_id}`)
  return parts.join(' · ')
}

function onAnswerClick(e, msg) {
  const chip = e.target.closest('.cite-chip')
  if (!chip) return
  const idx = Number(chip.dataset.cite)
  msg.showRefs = true
  msg.highlightIdx = idx
  nextTick(() => {
    const card = document.getElementById(`cite-${msg.id}-${idx}`)
    if (card) {
      card.scrollIntoView({ behavior: 'smooth', block: 'center' })
      setTimeout(() => { if (msg.highlightIdx === idx) msg.highlightIdx = null }, 2800)
    } else {
      ElMessage.warning(`引用 [${idx}] 不在本条返回的参考列表中`)
    }
  })
}

function usePreset(q) {
  input.value = q
  send()
}

function buildPayload(query, attachmentIds = []) {
  const s = props.settings
  return {
    query,
    top_k: Math.min(20, Math.max(1, Number(s.topK) || 5)),
    config: s.config,
    city: s.city || null,
    use_rewrite: s.config === 'D' ? false : !!s.useRewrite,
    attachment_ids: attachmentIds
  }
}

async function send() {
  if (loading.value) return
  const prepared = attachmentRef.value?.prepareForSend() || { ok: true, attachmentIds: [], attachments: [] }
  if (!prepared.ok) {
    ElMessage.warning(prepared.message)
    return
  }
  const typed = input.value.trim()
  const query = typed || (prepared.attachmentIds.length ? '请根据我附加的文件内容作答，并列出主要结论与限制条件。' : '')
  if (!query) { inputRef.value?.focus?.(); return }
  const attachmentIds = prepared.attachmentIds || []

  messages.value.push({ id: ++msgSeq, role: 'user', text: query, attachments: prepared.attachments || [] })
  const ai = {
    id: ++msgSeq,
    role: 'ai',
    text: '',
    loading: true,
    phase: '正在检索法规条款并重排序…',
    citations: [],
    steps: [],
    meta: {},
    error: '',
    stopped: false,
    showRefs: true,
    highlightIdx: null
  }
  messages.value.push(ai)
  input.value = ''
  attachmentRef.value?.consumeSentItems()
  loading.value = true
  scrollBottom()

  abortCtrl = new AbortController()
  const timer = setTimeout(() => {
    if (ai.loading && !ai.text) ai.phase = '正在进行 LLM 无依据判官复核与生成（首次加载模型约需 10–20 秒）…'
  }, 2500)

  try {
    const useAgent = agentMode.value
    if (props.settings.stream) {
      const streamFn = useAgent ? streamAgentChat : streamChat
      await streamFn(buildPayload(query, attachmentIds), {
        onReferences(data) {
          ai.citations = data.citations || []
          ai.steps = data.steps || []
          ai.meta = {
            ...ai.meta,
            agent_mode: useAgent,
            judge_verdict: data.judge_verdict,
            threshold_refused: data.threshold_refused,
            refused: data.refused,
            confidence: data.confidence,
            refusal_signal: data.refusal_signal,
            llm_provider: data.llm_provider,
            llm_model: data.llm_model
          }
          if (data.refused) ai.phase = '正在生成拒答说明…'
          else ai.phase = `已检索到 ${ai.citations.length} 条参考，正在生成答案…`
        },
        onDelta(text) {
          ai.text += text
          scrollBottom()
        },
        onError(data) {
          ai.error = data.message || '流式生成中断'
          if (data.detail) ai.error += `（${data.detail}）`
          scrollBottom()
        },
        onDone(data) {
          if (Array.isArray(data.citations)) ai.citations = data.citations
          ai.meta = { ...ai.meta, ...data }
        }
      }, abortCtrl.signal)
      if (!ai.text && !ai.error && !ai.stopped) {
        ai.text = ai.meta.refused ? '资料中未找到相关内容。' : '（模型未返回内容，请重试或在左侧测试/切换模型服务）'
      }
    } else {
      const jsonFn = useAgent ? jsonAgentChat : jsonChat
      const data = await jsonFn(buildPayload(query, attachmentIds))
      ai.text = data.answer || ''
      ai.citations = data.citations || []
      ai.steps = data.steps || []
      ai.meta = { ...data, agent_mode: useAgent }
    }
  } catch (e) {
    if (e.name === 'AbortError') {
      ai.stopped = true
      if (!ai.text) ai.text = '（已手动停止生成）'
    } else {
      ai.error = e.message || String(e)
    }
  } finally {
    clearTimeout(timer)
    ai.loading = false
    loading.value = false
    abortCtrl = null
    scrollBottom()
  }
}

function onKeydown(e) {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault()
    send()
  }
}

function stopGen() {
  if (abortCtrl) abortCtrl.abort()
}

function clearMessages() {
  if (loading.value) return
  messages.value = []
}

defineExpose({ clearMessages, setComposerWidth, composerWidth })
</script>

<style scoped>
.chat-panel { display: flex; flex-direction: column; height: calc(100vh - 60px); min-height: 0; overflow: hidden; background: #f5f6f8; }
.chat-scroll { flex: 1; min-height: 0; overflow-y: auto; padding: 26px 32px 16px; }
.chat-inner { max-width: 980px; margin: 0 auto; }

.welcome { text-align: center; padding: 32px 12px 16px; }
.welcome-icon {
  width: 56px; height: 56px; margin: 0 auto 14px; border-radius: 14px; background: #111827; color: #fff;
  display: flex; align-items: center; justify-content: center; font-size: 25px; font-weight: 700;
}
.welcome h2 { margin: 0 0 8px; font-size: 24px; color: #111827; }
.welcome p { margin: 0 0 28px; color: #6b7280; font-size: 14px; line-height: 1.65; }
.preset-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; text-align: left; max-width: 840px; margin: 0 auto; }
.preset-card { cursor: pointer; border-radius: 12px; transition: all .15s; }
.preset-card:hover { border-color: #111827; transform: translateY(-1px); }
.preset-tag { font-size: 11px; color: #6b7280; margin-bottom: 4px; }
.preset-q { font-weight: 600; color: #111827; font-size: 13.5px; }

.msg-user { display: flex; justify-content: flex-end; margin: 18px 0 12px; }
.msg-user-bubble {
  background: #111827; color: #fff; padding: 11px 16px; border-radius: 14px 14px 3px 14px;
  max-width: 78%; white-space: pre-wrap; word-break: break-word; font-size: 14.5px; line-height: 1.65;
}
.msg-ai { border-radius: 4px 14px 14px 14px; margin-bottom: 20px; border-color: #e5e7eb; }
.ai-head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 12px; }
.ai-name { font-weight: 700; font-size: 13.5px; margin-right: 4px; }
.ai-meta { margin-left: auto; font-size: 11.5px; color: #9ca3af; }

.ai-body { font-size: 14.5px; line-height: 1.85; color: #111827; }
.ref-bbox { display: flex; align-items: center; gap: 8px; font-size: 12px; color: #111827; margin-top: 4px; }
.bbox-frame { position: relative; display: inline-block; width: 56px; height: 32px; border: 1px solid #111827; background: #fff; }
.bbox-rect { position: absolute; border: 2px solid #111827; box-sizing: border-box; }
.bbox-coords { font-family: monospace; }
.agent-steps { margin: 0 0 12px; padding: 10px 14px 10px 30px; border: 1px solid #e5e7eb; border-radius: 8px; background: #fcfcfd; font-size: 12.5px; color: #374151; line-height: 1.7; }
.agent-steps li + li { margin-top: 3px; }
.agent-mode-btn { border: 1px solid #d1d5db; border-radius: 6px; }
.loading-box { display: flex; align-items: center; gap: 10px; color: #6b7280; padding: 6px 0; font-size: 13.5px; }

.refs-section { margin-top: 16px; padding-top: 12px; border-top: 1px dashed #d1d5db; }
.refs-toggle { font-weight: 700; font-size: 13px; color: #111827; padding: 0; }
.refs-list { display: flex; flex-direction: column; gap: 10px; margin-top: 6px; }
.ref-card { border: 1px solid #e5e7eb; border-radius: 10px; padding: 12px 14px; background: #fcfcfd; transition: box-shadow .25s, border-color .25s; }
.ref-card.ref-highlight { border-color: #111827; box-shadow: 0 0 0 3px rgba(17, 24, 39, 0.14); background: #fff; }
.ref-head { display: flex; align-items: flex-start; gap: 8px; flex-wrap: wrap; }
.ref-num { background: #111827; color: #fff; font-size: 11px; font-weight: 700; border-radius: 4px; padding: 2px 7px; flex-shrink: 0; }
.ref-title { font-weight: 700; font-size: 13px; flex: 1; min-width: 200px; }
.ref-excerpt { margin-top: 8px; font-size: 13px; color: #374151; white-space: pre-wrap; background: #fff; border: 1px solid #e5e7eb; border-radius: 6px; padding: 9px 11px; line-height: 1.7; max-height: 260px; overflow-y: auto; }
.ref-foot { margin-top: 6px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; font-size: 11px; color: #9ca3af; }

.composer-wrap { flex-shrink: 0; max-height: 58vh; overflow-y: auto; padding: 8px 32px 16px; background: linear-gradient(to top, #f5f6f8 85%, rgba(245,246,248,0)); }
.composer-box { box-sizing: border-box; width: 100%; max-width: 980px; margin: 0 auto; background: #fff; border: 1px solid #e5e7eb; border-radius: 14px; padding: 10px 14px; box-shadow: 0 6px 20px rgba(0,0,0,0.04); transition: max-width .18s ease; }
.composer-box.composer-drop-over { border-color: #111827; box-shadow: 0 0 0 3px rgba(17,24,39,0.12); }
.composer-bar { display: flex; justify-content: space-between; align-items: center; margin-top: 8px; flex-wrap: wrap; gap: 8px; }
.composer-hint { font-size: 12px; color: #6b7280; line-height: 1.5; }
.composer-btns { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.width-switch { display: inline-flex; border: 1px solid #d1d5db; border-radius: 6px; overflow: hidden; }
.width-btn { border: 0; background: #fff; color: #374151; font-size: 12px; padding: 6px 9px; cursor: pointer; }
.width-btn + .width-btn { border-left: 1px solid #d1d5db; }
.width-btn.active { background: #111827; color: #fff; }
.msg-user-attachments { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 6px; }
.user-att-chip { font-size: 11px; background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.38); padding: 2px 7px; border-radius: 4px; max-width: 240px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

:deep(.answer-html p) { margin: 0 0 10px; }
:deep(.answer-html p:last-child) { margin-bottom: 0; }
:deep(.cite-chip) {
  display: inline-flex; align-items: center; justify-content: center; min-width: 24px; height: 20px;
  padding: 0 5px; margin: 0 2px; font-size: 11px; font-weight: 700; border-radius: 4px;
  background: #f3f4f6; color: #111827; border: 1px solid #d1d5db; cursor: pointer; vertical-align: 2px;
}
:deep(.cite-chip:hover) { background: #111827; color: #fff; }
:deep(.streaming-cursor::after) { content: '▍'; animation: blink 1s infinite; }
@keyframes blink { 50% { opacity: 0; } }

@media (max-width: 768px) {
  .preset-grid { grid-template-columns: 1fr; }
  .chat-scroll { padding: 16px 12px; }
  .composer-wrap { padding: 8px 12px 12px; }
}
</style>
